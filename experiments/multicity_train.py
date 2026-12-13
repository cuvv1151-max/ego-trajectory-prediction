"""Matched-budget comparisons for the ten-coefficient lane head."""
import json
import sys
from pathlib import Path
import torch
import numpy as np
from experiments.multicity_split import ROOT, TRAIN, OUT, load, audit, digest
from experiments.train_frenet import Head, prepare, context, observations, histories, SEEDS, verified
from experiments.train_distill import load_student, blend
from experiments.prepare_distill import logged_xy
from experiments.train_ppo import read_replay
from experiments.holdout import manifest, LOCK
from experiments.evaluate_multimodal import save
from src.features.hdmap import read_map

METHODS = ("pittsburgh","joint","finetune")


@torch.no_grad()
def cache(part,path):
    assert part in TRAIN
    d = load(part)
    layers = read_map(path)
    nets = {s:load_student(layers,d["parent"],s,"student") for s in SEEDS}
    batches = {s:[] for s in SEEDS}
    flags = []
    for ids in histories():
        args = d["poses"][:,ids],d["times"][:,ids],d["boxes"],d["offsets"],ids
        raw,actors = observations(*args)
        ctx = context(raw,*args,layers)[:,1]
        keep = ctx[:,0]>0
        flags.append(keep)
        if not keep.any():
            continue
        truth = logged_xy(d["times"][keep],d["poses"][keep],ids[-1])
        for s,net in nets.items():
            pred,prior,obs = net.encode_candidates(args[0][keep,-1],raw[keep],actors[keep])
            logits = net.model(obs,prior)[0].logits
            batches[s].append((pred,logits,torch.from_numpy(ctx[keep]),torch.from_numpy(truth).float()))
    for s,items in batches.items():
        arrays = [torch.cat(v) for v in zip(*items)]
        torch.save(dict(split=digest(),seed=s,part=part,data=arrays,anchors=np.size(flags),
                        episodes=int(np.any(flags,axis=0).sum())), ROOT/f"{part}_{s}.pt")
    print(part,np.size(flags),np.sum(flags),np.any(flags,axis=0).sum(),flush=True)


def loss(head,batch):
    pred,logits,ctx,truth = batch
    plan = blend(pred,head(logits,pred,ctx).softmax(1))
    return (plan-truth).norm(dim=-1).mean()


def city_weights(method,step):
    if method=="pittsburgh":
        return 1.,0.
    if method=="joint":
        return .5,.5
    if method=="finetune":
        return (1.,0.) if step<50 else (0.,1.)
    raise ValueError(method)


def train(path):
    audit((*TRAIN,"dev"))
    d = read_replay("train")
    layers = read_map(path)
    ctx = prepare(d,layers)[:,1]
    keep = ctx[:,0]>0
    rows = []
    for seed in SEEDS:
        pack = torch.load(OUT/f"distill_data_{seed}.pt",weights_only=True,map_location="cpu")
        assert (pack["digest"],pack["seed"])==(verified(),seed)
        np.testing.assert_array_equal(pack["idx"].numpy(),d["idx"])
        obs,prior,pred,_,truth = pack["data"]
        student = load_student(layers,d["parent"],seed,"student")
        with torch.no_grad():
            logits = student.model(obs[keep],prior[keep])[0].logits
        p = pred[keep],logits,ctx[keep],truth[keep]
        parts = []
        for part in TRAIN:
            item = torch.load(ROOT/f"{part}_{seed}.pt",weights_only=True,map_location="cpu")
            assert (item["part"],item["seed"],item["split"])==(part,seed,digest())
            parts.append(item)
        b = [torch.cat(v) for v in zip(*(item["data"] for item in parts))]
        for method in METHODS:
            head = Head()
            opt = torch.optim.Adam(head.parameters(),lr=.03)
            for step in range(101):
                a,c = city_weights(method,step)
                pit,bos = loss(head,p),loss(head,b)
                if step in (0,50,100):
                    rows.append([seed,method,step,len(p[0]),len(b[0]),sum(i["anchors"] for i in parts),
                                 sum(i["episodes"] for i in parts),pit.item(),bos.item()])
                if step==100:
                    break
                objective = a*pit+c*bos+.001*head.weight.square().sum()
                opt.zero_grad(set_to_none=True)
                objective.backward()
                opt.step()
            if method=="pittsburgh":
                old = torch.load(OUT/f"frenet_head_frenet_{seed}.pt",weights_only=True,map_location="cpu")
                torch.testing.assert_close(head.weight,old["state"]["weight"],atol=1e-6,rtol=1e-5)
            torch.save(dict(split=digest(),seed=seed,method=method,state=head.state_dict()),
                       ROOT/f"{method}_{seed}.pt")
            print(rows[-1],flush=True)
    save("multicity_training","seed method step pittsburgh_eligible boston_eligible boston_anchors "
         "boston_eligible_episodes pit_ade boston_ade",rows)


if __name__=="__main__":
    torch.set_num_threads(2)
    assert json.loads(LOCK.read_text())==manifest()
    if sys.argv[1]=="fit":
        train(Path(sys.argv[2]))
    else:
        cache(sys.argv[1],Path(sys.argv[2]))
