"""Train residual selectors solely on training-drive vehicle replays."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from experiments.train_joint import OUT, SEEDS, verified
from experiments.closed_loop import run
from experiments.replay_policy import Policy
from experiments.prepare_ranking import map_features
from experiments.evaluate_loop import align, contacts, off_map
from experiments.evaluate_multimodal import save
from src.features.hdmap import read_map
from src.models.lead_policy import LeadActorCritic, interactions
from src.models.ppo import ActorCritic, update
from src.models.ranking import features
from src.models.bicycle import DT


def read_replay(part):
    verified()
    plan = json.loads((OUT/"split.json").read_text())
    name = {"train":"ppo_train","dev":"replay","test":"ppo_test"}[part]
    with np.load(OUT/(name+".npz")) as z:
        data = dict(z)
    assert all(plan[d]==part for d in set(data["parent"]))
    with np.load(OUT/(part+".npz")) as z:
        np.testing.assert_array_equal(z["T"][data["idx"]],data["T"])
        np.testing.assert_array_equal(z["parent"][data["idx"]],data["parent"])
    return data


def sample(d, ids):
    bounds = d["offsets"]
    frames = (ids[:,None]*65+np.arange(65)).ravel()
    sizes = bounds[frames+1]-bounds[frames]
    boxes = np.concatenate([d["boxes"][bounds[i*65]:bounds[(i+1)*65]] for i in ids])
    return dict(poses=d["poses"][ids],times=d["times"][ids],boxes=boxes,
                offsets=np.r_[0,sizes.cumsum()])


class Selector:
    def __init__(self,layers,drives,seed,model=None,variant='ppo'):
        self.variant = variant
        self.generator = Policy(layers,drives,seed,load_rankers=False)
        self.model = model
        self.batch = []

    @torch.no_grad()
    def encode_candidates(self, pose, raw, actors):
        pred,prior,x,a,f = self.generator.candidates("multi",pose,raw,actors)
        maps = torch.from_numpy(map_features(pred.numpy(),pose,self.generator.layers))
        z = torch.cat(features(x,a,pred,prior,f,maps),2)
        obs = z.sign()*torch.log1p(z.abs())
        use_lead = self.variant == "ppo_v3"
        if use_lead:
            obs = torch.cat([obs, interactions(x, pred)], 2)
        return pred, prior, obs

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        pred, prior, obs = self.encode_candidates(pose, raw, actors)
        use_lead = self.variant == "ppo_v3"
        if self.model is None:
            self.model = (LeadActorCritic if use_lead else ActorCritic)(obs.size(-1))
        dist,v = self.model(obs,prior)
        if mode=="sample":
            action = dist.sample()
            self.batch.append((obs,prior,action,dist.log_prob(action),v))
        elif mode=="greedy":
            action = dist.logits.argmax(1)
        else:
            raise ValueError(mode)
        return self.select(pose, pred, action)

    def select(self, pose, pred, action):
        return pred[torch.arange(len(pose)),action].numpy()

    def rollout(self, data, mode):
        self.batch.clear()
        return run(self,mode,data["poses"][:,:5],data["times"][:,:5],
                   data["boxes"],data["offsets"])


WEIGHTS = {"ppo": .05, "ppo_v2": .20, "ppo_v3": .05}


def progress_term(disp, ref):
    length = np.linalg.norm(ref,axis=2)
    return ((disp*ref).sum(2)/np.maximum(length,.1)).clip(-1,length)


def rewards(trace,d,rings,progress_weight=.05):
    # Recorded ego is used only after the rollout, never as a policy input.
    pose = align(trace,d["times"][:,4:])
    truth = d["poses"][:,4:,:2]
    hit = contacts(pose,d["boxes"],d["offsets"])[:,1:].reshape(-1,12,5).any(2)
    out = off_map(pose,rings)[:,1:].reshape(-1,12,5).any(2)
    err = np.linalg.norm(pose[:,1:,:2]-truth[:,1:],axis=2).reshape(-1,12,5).mean(2)
    jerk = abs(np.diff(trace[:,:,5],axis=1)/DT).reshape(-1,12,5).mean(2)
    disp = np.diff(pose[:,::5,:2],axis=1)
    ref = np.diff(truth[:,::5],axis=1)
    progress = progress_term(disp,ref)
    r = progress_weight*progress - .12*np.minimum(err,8) - 2*hit - out - .015*jerk
    return torch.tensor(r.T,dtype=torch.float32)


def train(path, variant="ppo"):
    weight = WEIGHTS[variant]
    torch.set_num_threads(3)
    data = read_replay("train")
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    rows = []
    print(len(data["idx"]),"episodes",len(set(data["parent"])),"training drives",flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        selector = Selector(layers,data["parent"],seed,variant=variant)
        order = np.random.default_rng(seed).permutation(len(data["idx"]))
        for j,ids in enumerate(np.array_split(order,6),1):
            d = sample(data,ids)
            trace = selector.rollout(d,"sample")
            reward = rewards(trace,d,rings,weight)
            if j==1:
                opt = torch.optim.Adam(selector.model.parameters(),lr=.001)
            stats = update(selector.model,opt,selector.batch,reward)
            row = [seed,j,len(ids),reward.sum(0).mean().item(),*stats]
            print(row,flush=True)
            rows.append(row)
            save(variant+"_training","seed update episodes return_mean loss approx_kl clip_fraction",rows)
        torch.save(dict(state=selector.model.state_dict(),seed=seed,digest=verified(),
                        width=selector.batch[0][0].size(-1),updates=6,
                        progress_weight=weight),OUT/f"{variant}_{seed}.pt")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("map",type=Path)
    parser.add_argument("--variant",choices=WEIGHTS,default="ppo")
    args = parser.parse_args()
    train(args.map,args.variant)
