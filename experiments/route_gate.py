"""Route ranking and state-dependent fallback on Boston train/development."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from experiments.route_bank import (bank, DIR, SEEDS, read, load, digest, batch, blend,
    proposals, lengths_of, read_map, load_student, run, stats, METRICS)
from experiments.longitudinal import data, inputs, TRAIN

MODES = ("student","map8","hard","soft","rank","rank_gate")


def gate(v,mode):
    if mode in ("hard","rank_gate"):
        return (v>=.5).float()
    if mode=="soft":
        return ((v-.5)/1.5).clamp(0,1)
    if mode=="student":
        return torch.zeros_like(v)
    if mode in ("map8","rank"):
        return torch.ones_like(v)
    raise ValueError(mode)


def features(a,b,x,counts):
    n = len(a)
    prior = b[:,:4].repeat(1,2)
    original = a[:,:4].repeat(1,2,1,1)
    diff = a-original
    alt = torch.zeros_like(b)
    alt[:,4:] = 1
    side = torch.stack([prior/3,b/3,alt,(counts>0).float()[:,None].expand_as(b),
                        counts[:,None].expand_as(b)/4,diff.norm(dim=-1).mean(2)/3,
                        a[:,:,-1,1].abs()/5],2)
    return torch.cat([x[:,:11,None].transpose(1,2).expand(n,8,11),
                      a.flatten(2)/10,diff.flatten(2)/5,side],2).clamp(-5,5)


def ranker():
    net = nn.Sequential(nn.Linear(42,32),nn.SiLU(),nn.Linear(32,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def fit(s,layers,lengths):
    torch.manual_seed(s)
    c = read(TRAIN)
    train_poses = []
    for part in TRAIN:
        d = load(part)
        np.testing.assert_array_equal(d["parent"],read([part])["parent"])
        train_poses.append(d["poses"][:,4].copy())
    assert set(c["parent"]).isdisjoint(read(["dev"])["parent"])
    x,v,_ = data(TRAIN)
    p,z,_,truth = batch(c,s)
    _,mapped,count = proposals(np.concatenate(train_poses),p.numpy(),z.numpy(),layers,lengths)
    a,b = bank(p,z,torch.from_numpy(mapped),4)
    f = features(a,b,x,torch.from_numpy(count))
    err = (a-truth[:,None]).norm(dim=-1).mean(2)
    target = (-err/.5).softmax(1)
    net = ranker()
    opt = torch.optim.AdamW(net.parameters(),lr=.01)
    for _ in range(100):
        score = b+net(f).squeeze(-1).clamp(-3,3)
        ade = (blend(a,score.softmax(1))-truth).norm(dim=-1).mean(1)
        ce = -(target*score.log_softmax(1)).sum(1)
        loss = (ade+.1*ce).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(seed=s,split=digest(),state=net.state_dict()),DIR/f"route_gate_{s}.pt")
    print("fit",s,len(p),loss.item(),flush=True)
    return net.eval()


def predict(p,z,extra,count,x,v,head,mode):
    a,b = bank(p,z,extra,4)
    if mode in ("rank","rank_gate"):
        b = b+head(features(a,b,x,count)).squeeze(-1).clamp(-3,3)
    w = gate(v,mode)[:,None]
    weights = w*b.softmax(1)
    weights[:,:4] += (1-w)*z.sort(1,descending=True).values.softmax(1)
    proposal = blend(a,weights)
    # Exact student order avoids small differences from summing sorted modes.
    final = torch.where((w==0)[:,:,None],blend(p,z.softmax(1)),proposal)
    return final,a[torch.arange(len(a)),weights.argmax(1)],weights[:,4:].sum(1)


class Policy:
    def __init__(self,net,layers,lengths,head,method):
        self.net,self.layers,self.lengths = net,layers,lengths
        self.head,self.method = head,method

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        p,prior,obs = self.net.encode_candidates(pose,raw,actors)
        z = self.net.model(obs,prior)[0].logits
        x,v = inputs(raw,actors)
        _,mapped,count = proposals(pose,p.numpy(),z.numpy(),self.layers,self.lengths)
        return predict(p,z,torch.from_numpy(mapped),torch.from_numpy(count),x,v,self.head,self.method)[0].numpy()


def evaluate(path,s,resume):
    assert s in SEEDS
    torch.set_num_threads(2)
    layers = read_map(path)
    lengths = lengths_of(layers[0])
    dest = DIR/f"rg_{s}.npz"
    if resume and dest.exists():
        checkpoint = torch.load(DIR/f"route_gate_{s}.pt",weights_only=True,map_location="cpu")
        assert (checkpoint["seed"],checkpoint["split"])==(s,digest())
        head = ranker()
        head.load_state_dict(checkpoint["state"])
        head.eval()
    else:
        head = fit(s,layers,lengths)
    c,d = read(["dev"]),load("dev")
    np.testing.assert_array_equal(c["parent"],d["parent"])
    x,v,_ = data(["dev"])
    p,z,_,y = batch(c,s)
    out = dict(T=d["T"],split=digest())
    with np.load(DIR/f"routes_{s}.npz") as old,torch.no_grad():
        assert old["split"].item()==digest()
        np.testing.assert_array_equal(d["T"],old["T"])
        extra,count = torch.from_numpy(old["mapped"]),torch.from_numpy(old["routes"])
        for m in MODES:
            result,top,mass = predict(p,z,extra,count,x,v,head,m)
            out[m+"/ade"] = (result-y).norm(dim=-1).mean(1).numpy()
            out[m+"/top"] = (top-y).norm(dim=-1).mean(1).numpy()
            out[m+"/mass"] = mass.numpy()
            if m in MODES[:2]:
                np.testing.assert_allclose(out[m+"/ade"],old[m+"/blend"],atol=1e-6)
                for k in METRICS:
                    out[m+"/"+k] = old[m+"/"+k]
    if resume and dest.exists():
        with np.load(dest) as cached:
            for k in out:
                np.testing.assert_array_equal(cached[k],out[k])
            out.update(dict(cached))
    np.savez(dest,**out)
    net = load_student(layers,d["parent"],s,"student")
    rings = list(layers[1].values())+layers[2]
    for m in MODES[2:]:
        if m+"/mean_error" in out:
            continue
        policy = Policy(net,layers,lengths,head,m)
        trace = run(policy,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
        values = stats(trace,d,rings)
        for k in METRICS:
            out[m+"/"+k] = values[k]
        print(s,m,values["mean_error"].mean(),flush=True)
        np.savez(dest,**out)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),int(sys.argv[2]),"--resume" in sys.argv)

