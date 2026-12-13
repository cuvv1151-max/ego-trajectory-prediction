"""Frozen T=1 student, map tokens and an ego-conditioned four-head residual."""
from pathlib import Path
import sys
import torch
from torch import nn
import numpy as np
from experiments.neighbor_attention import TRAIN, batch, blend
from experiments.neighbor_loop import (DIR, SEEDS, read, digest, load, read_map,
    load_student, Policy, simulate, stats, METRICS, Interaction, MODES)

NEW = ("uniform_mlp","cross")
ALL = (*MODES,*NEW)


class Cross(nn.Module):
    def __init__(self,uniform=False):
        super().__init__()
        self.uniform = uniform
        self.query = nn.Linear(7,16)
        self.key = nn.Linear(14,16,bias=False)
        self.value = nn.Sequential(nn.Linear(14,16),nn.Tanh())
        self.out = nn.Linear(16,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def weights(self,p,x):
        b,n,_ = x.shape
        valid = x[:,:,0]>0
        # Shared ego speed, curvature and junction status plus predicted motion.
        shared = (x[:,:,[8,12,13]]*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        motion = p[:,:,[0,-1]].mean(1).reshape(b,4)/10
        q = self.query(torch.cat([shared,motion],1)).reshape(b,1,4,4)
        k = self.key(x).reshape(b,n,4,4)
        scores = (q*k).sum(-1)/2
        if self.uniform:
            scores = torch.zeros_like(scores)
        return scores.masked_fill(~valid[:,:,None],-1e9).softmax(1)*valid[:,:,None]

    def forward(self,p,z,x):
        w = self.weights(p,x)
        v = self.value(x).reshape(len(x),x.size(1),4,4)
        context = (w.unsqueeze(-1)*v).sum(1).flatten(1)
        end = p[:,:,-1,0]
        short = ((end.mean(1,keepdim=True)-end)/3).clamp(-3,3)
        return blend(p,(z+(short*self.out(context)).clamp(-1,1)).softmax(1))


def fit(data,s,uniform):
    torch.manual_seed(s)
    net = Cross(uniform)
    p,z,x,y = batch(data,s)
    valid = x[:,:,0].sum(1)>0
    p,z,x,y = [v[valid] for v in (p,z,x,y)]
    opt = torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.01)
    for _ in range(100):
        loss = (net(p,z,x)-y).norm(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def evaluate(path,s):
    assert s in SEEDS
    torch.set_num_threads(2)
    train,c,d = read(TRAIN),read(["dev"]),load("dev")
    assert set(train["parent"]).isdisjoint(c["parent"])
    np.testing.assert_array_equal(c["parent"],d["parent"])
    p,z,x,y = batch(c,s)
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    student = load_student(layers,d["parent"],s,"student")
    data = dict(split=digest(),T=d["T"])
    with np.load(DIR/f"loop{s}.npz") as base:
        assert base["split"].item()==digest()
        np.testing.assert_array_equal(base["parent"],c["parent"])
        for m in MODES:
            for k in METRICS:
                data[m+"/"+k] = base[m+"/"+k]
    for m in ALL:
        if m in NEW:
            head = fit(train,s,m=="uniform_mlp")
            torch.save(dict(seed=s,mode=m,split=digest(),state=head.state_dict()),DIR/f"round2_{m}_{s}.pt")
            trace,active = simulate(Policy(student,head,layers),d)
            np.testing.assert_array_equal(active[0],x[:,0,0].numpy()>0)
            result = stats(trace,d,rings)
            for k in METRICS:
                data[m+"/"+k] = result[k]
        else:
            head = Interaction(m)
            if m!="student":
                item = torch.load(DIR/f"{m}_{s}.pt",weights_only=True,map_location="cpu")
                assert (item["mode"],item["seed"],item["split"])==(m,s,digest())
                head.load_state_dict(item["state"])
        with torch.no_grad():
            if m=="cross":
                w = head.weights(p,x)
                u = Cross(True).weights(p,x)
                data["tv"] = ((w-u).abs().sum(1)/2).mean(1).numpy()
            data[m+"/ade"] = (head(p,z,x)-y).norm(dim=-1).mean(1).numpy()
        print(s,m,data[m+"/ade"].mean(),data[m+"/mean_error"].mean(),flush=True)
    np.savez(DIR/f"round2_{s}.npz",**data)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),int(sys.argv[2]))
