"""Standalone 3 s predictors with matched history and training schedule."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from src.models.history5 import History5,history
from src.features.route_bank import proposals,lengths_of
from experiments.route_gate import (DIR,TRAIN,SEEDS,load,read,read_map,digest,
                                    run,stats,METRICS,data)
from experiments.replay_policy import observations
from experiments.prepare_distill import logged_xy

NEW = ("mlp","gru","transformer","multi_task","lane","fusion")
ALL = ("student","hard","cv",*NEW)


def context(raw,actors,pose,prior,layers,lengths):
    # No future route. Project a constant velocity extrapolation onto one path.
    cv = prior.numpy()
    _,paths,count = proposals(pose,np.repeat(cv[:,None],4,axis=1),
                              np.zeros((len(raw),4)),layers,lengths)
    offset = (paths[:,0]-cv)/5
    offset[count==0] = 0
    a = actors[:,:4]
    xy = a[:,:,-1,:2]
    velocity = (xy-a[:,:,-2,:2])*40/raw[:,11,None,None]
    velocity *= (a[:,:,-2,4]*a[:,:,-1,4])[:,:,None]
    agents = np.concatenate([xy,velocity/10],2)
    return torch.tensor(np.c_[offset.reshape(-1,12),agents.reshape(-1,16)],dtype=torch.float32).clamp(-4,4)


def mask(ctx,m):
    if m=="fusion":
        return ctx
    out = torch.zeros_like(ctx)
    if m=="lane":
        out[:,:12] = ctx[:,:12]
    return out


def prepare(layers,lengths):
    drives = set()
    for part in (*TRAIN,"dev"):
        d,c = load(part),read([part])
        assert drives.isdisjoint(d["parent"])
        drives.update(d["parent"])
        np.testing.assert_array_equal(c["parent"],d["parent"])
        np.testing.assert_allclose(c["truth"],logged_xy(d["times"],d["poses"],4),atol=1e-5)
        raw,a = observations(d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],range(5))
        seq,prior = history(raw)
        ctx = context(raw,a,d["poses"][:,4],prior,layers,lengths)
        y = data([part])[2]
        torch.save(dict(split=digest(),part=part,items=(seq,prior,ctx,torch.from_numpy(c["truth"]),y)),
                   DIR/f"h5_{part}.pt")
        print(part,len(y),flush=True)


def fetch(parts):
    if not set(parts)<=set((*TRAIN,"dev")):
        raise ValueError(parts)
    packs = [torch.load(DIR/f"h5_{p}.pt",map_location="cpu",weights_only=True) for p in parts]
    assert all(a["split"]==digest() and a["part"]==p for a,p in zip(packs,parts))
    return [torch.cat(x) for x in zip(*(a["items"] for a in packs))]


def fit(train,m,s,scale_kind="quadratic",*,destination=None):
    seq,prior,ctx,y,label = train
    torch.manual_seed(s)
    model = History5(m if m in NEW[:3] else "transformer", scale_kind)
    ctx = mask(ctx,m)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    gen = torch.Generator().manual_seed(s)
    for _ in range(24):
        for i in torch.randperm(len(y),generator=gen).split(256):
            p,z = model(seq[i],prior[i],ctx[i])
            loss = (p-y[i]).norm(dim=-1).mean()
            if m in NEW[3:]:
                loss = loss+.1*F.cross_entropy(z,label[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    if destination is None:
        if scale_kind != "quadratic":
            raise ValueError("Provide a separate checkpoint for a new scale")
        destination = DIR/f"h5_{m}_{s}.pt"
    torch.save(dict(seed=s,mode=m,scale_kind=scale_kind,split=digest(),state=model.state_dict()),destination)
    return model.eval()


class Policy:
    def __init__(self,m,model,layers,lengths):
        self.m,self.model,self.layers,self.lengths = m,model,layers,lengths

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        seq,prior = history(raw)
        if self.m=="cv":
            return prior.numpy()
        ctx = torch.zeros(len(seq),28)
        if self.m in ("lane","fusion"):
            ctx = context(raw,actors,pose,prior,self.layers,self.lengths)
        return self.model(seq,prior,mask(ctx,self.m))[0].numpy()


def evaluate(s,layers,lengths):
    assert s in SEEDS
    train = fetch(TRAIN)
    seq,prior,ctx,y,label = fetch(["dev"])
    d = load("dev")
    rings = list(layers[1].values())+layers[2]
    dest = DIR/f"h5_eval_{s}.npz"
    out = dict(split=digest(),T=d["T"],label=label.numpy())
    with np.load(DIR/f"rg_{s}.npz") as z:
        np.testing.assert_array_equal(z["T"],d["T"])
        assert z["split"].item()==digest()
        for m in ALL[:2]:
            for k in ("ade",*METRICS):
                out[m+"/"+k] = z[m+"/"+k]
    if "--resume" in sys.argv and dest.exists():
        with np.load(dest) as prev:
            for k in out:
                np.testing.assert_array_equal(out[k],prev[k])
            out.update(dict(prev))
    for m in ALL[2:]:
        if m+"/mean_error" in out:
            continue
        model = None if m=="cv" else fit(train,m,s)
        with torch.no_grad():
            p = prior
            if model is not None:
                p,z = model(seq,prior,mask(ctx,m))
                out[m+"/params"] = sum(w.numel() for w in model.parameters())
                if m in NEW[3:]:
                    out[m+"/cls"] = z.argmax(1).numpy()
        out[m+"/ade"] = (p-y).norm(dim=-1).mean(1).numpy()
        policy = Policy(m,model,layers,lengths)
        trace = run(policy,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
        values = stats(trace,d,rings)
        for k in METRICS:
            out[m+"/"+k] = values[k]
        print(s,m,out[m+"/ade"].mean(),values["mean_error"].mean(),flush=True)
        np.savez(dest,**out)


if __name__=="__main__":
    torch.set_num_threads(2)
    layers = read_map(Path(sys.argv[1]))
    lengths = lengths_of(layers[0])
    if sys.argv[2]=="prepare":
        prepare(layers,lengths)
    else:
        evaluate(int(sys.argv[2]),layers,lengths)
