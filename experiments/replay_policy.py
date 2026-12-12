"""Rebuild history and infer trajectories at simulated poses."""
import numpy as np
import torch
from experiments.train_joint import OUT, checkpoint
from experiments.train_hdmap import expand, clear_lead
from experiments.prepare_hdmap import filter_lead
from experiments.prepare_ranking import map_features
from experiments.rank_candidates import folds
from src.features.hdmap import match, reachable
from src.models.multimodal import Modes
from src.models.ranking import features, Ranker


def observations(pose, times, boxes, offsets, indices):
    """Five observed poses and five replay frames per scene. No future samples."""
    n = len(pose)
    yaw = pose[:,-1,2]
    c,s = np.cos(yaw),np.sin(yaw)
    rot = np.stack([c,-s,s,c],1).reshape(n,2,2)
    hist = (pose[:,:,:2]-pose[:,-1:,:2]) @ rot
    dt = np.diff(times,axis=1)
    t = times-times[:,-1:]
    coeff = np.linalg.pinv(np.stack([t*t,t,np.ones_like(t)],2))
    fit = (coeff @ hist)[:,:,0]
    x = np.zeros((n,21))
    x[:,:8] = hist[:,:4].reshape(n,8)
    x[:,8:12] = dt
    x[:,17:19] = np.column_stack([fit[:,1],2*fit[:,0]])
    a = np.zeros((n,5,5,5))
    for i in range(n):
        frames = [boxes[offsets[i*65+j]:offsets[i*65+j+1]] for j in indices]
        actors = frames[-1]
        if not len(actors):
            continue
        local = (actors[:,1:3]-pose[i,-1,:2]) @ rot[i]
        dist = np.linalg.norm(local,axis=1)
        near = np.argsort(dist)[:5]
        near = near[dist[near]<=40]
        prev = [{r[0]:r[1:3] for r in frame} for frame in frames]
        for j,k in enumerate(near):
            key = actors[k,0]
            for h,lookup in enumerate(prev):
                if key in lookup:
                    pt = (lookup[key]-pose[i,-1,:2]) @ rot[i]
                    a[i,j,h] = [*pt/40,*((pt-hist[i,h])/40),1]
        eligible = np.flatnonzero((local[:,0]>0)&(local[:,0]<40)&(abs(local[:,1])<2))
        if not len(eligible):
            continue
        k = eligible[local[eligible,0].argmin()]
        key = actors[k,0]
        x[i,12:15] = [1,*local[k]]
        obs = []
        for lookup in prev[::-1]:
            if key not in lookup:
                break
            obs.append(((lookup[key]-pose[i,-1,:2]) @ rot[i])[0])
        if len(obs)>=2:
            x[i,15:17] = [1,(obs[0]-obs[1]+hist[i,-2,0])/dt[i,-1]]
        if len(obs)>=3:
            tt = t[i,-len(obs):]
            tt = tt-tt.mean()
            x[i,19:21] = [1,tt @ obs[::-1]/(tt @ tt)]
    return x,a


class Policy:
    def __init__(self, layers, drives, seed, load_rankers=True):
        self.layers = layers
        self.edges = reachable(layers[3],layers[0])
        self.fold = folds(drives)
        self.p = torch.load(OUT/f"hdmap_geometry_{seed}.pt",weights_only=True,map_location="cpu")
        self.encoder = expand(checkpoint("mixed",seed))
        self.encoder.load_state_dict(self.p["state"])
        self.encoder.eval()
        self.nets = {}
        for name,k in [("one",1),("multi",4)]:
            net = Modes(k)
            net.load_state_dict(torch.load(OUT/f"{name}_{seed}.pt",weights_only=True,map_location="cpu")["state"])
            self.nets[name] = net.eval()
        self.rankers = []
        if not load_rankers:
            return
        for i in range(5):
            pack = torch.load(OUT/f"rank_full_{seed}_{i}.pt",weights_only=True,map_location="cpu")
            net = Ranker(pack["mean"].numel())
            net.load_state_dict(pack["state"])
            self.rankers.append((net.eval(),pack["mean"],pack["sd"]))

    @torch.inference_mode()
    def candidates(self, mode, pose, raw, actors):
        lines, areas, junctions, _ = self.layers
        road,geo,count,_ = match(pose[:,:2],pose[:,2],lines,areas,junctions)
        removal = filter_lead(raw,pose,road,geo,count,areas,junctions,self.edges)==1
        x = clear_lead(torch.tensor(raw,dtype=torch.float32),removal)
        a = torch.tensor(actors,dtype=torch.float32)
        f = torch.tensor(geo,dtype=torch.float32)
        p = self.p
        u = torch.cat([(x-p["mu"])/p["sd"],((f-p["map_mean"])/p["map_std"]).clamp(-5,5)],1)
        q,mem = self.encoder.encode(u,a)
        base = self.encoder.head(torch.cat([q,mem[:,-1]],1)).view(-1,6,2)*p["scale"]
        base += (-x[:,None,6:8]/x[:,None,11:12])*torch.arange(1,7)[None,:,None]*.5
        net = self.nets["one" if mode=="one" else "multi"]
        pred,logits = net(q,mem,base,p["scale"])
        return pred, logits, x, a, f

    @torch.inference_mode()
    def plan(self, mode, pose, raw, actors):
        pred, logits, x, a, f = self.candidates(mode, pose, raw, actors)
        choice = logits.argmax(1)
        if mode=="ranked":
            assert self.rankers
            maps = torch.from_numpy(map_features(pred.numpy(),pose,self.layers))
            feat = torch.cat(features(x,a,pred,logits,f,maps),2)
            for j,(rank,mu,sd) in enumerate(self.rankers):
                mask = self.fold==j
                choice[mask] = rank(((feat[mask]-mu)/sd).clamp(-6,6)).argmin(1)
        return pred[torch.arange(len(x)),choice].numpy()
