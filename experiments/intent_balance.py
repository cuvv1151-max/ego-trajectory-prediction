"""Round 3.5. Train on three shards, set the low-speed threshold on the fourth."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from experiments.longitudinal import (TRAIN, DIR, SEEDS, data, read, load, digest, batch,
    classify, plan, inputs, load_student, read_map, run, stats, METRICS, blend)

METHODS = ("ce","weighted","focal","sample","hierarchy","threshold")


def fit(x,y,s,method,n):
    torch.manual_seed(s)
    model = nn.Sequential(nn.Linear(11,48),nn.SiLU(),nn.Linear(48,n))
    opt = torch.optim.AdamW(model.parameters(),lr=.01)
    freq = torch.bincount(y,minlength=n).float()
    assert freq.min()>0
    for _ in range(150):
        if method=="sample":
            ids = torch.multinomial(1/freq[y],len(y),replacement=True)
            a,b = x[ids],y[ids]
        else:
            a,b = x,y
        loss = nn.functional.cross_entropy(model(a),b,reduction="none")
        if method=="weighted":
            w = freq[b].rsqrt()
            loss = loss*w/w.mean()
        if method=="focal":
            loss = loss*(1-(-loss).exp()).square()
        opt.zero_grad()
        loss.mean().backward()
        opt.step()
    return model.eval()


def cutoff(p,y,cap=.05):
    # Max recall, then min false alarms, then largest cutoff. Never split ties.
    assert y.any() and (~y).any()
    choices = []
    for t in np.unique(np.r_[p,1.]):
        hit = p>=t
        fp = hit[~y].mean()
        if fp<=cap:
            choices.append((hit[y].mean(),-fp,float(t)))
    return max(choices)[2]


class Head(nn.Module):
    def __init__(self,train,s,method):
        super().__init__()
        x,v,y = train
        x = x[:,:11]
        self.register_buffer("shift",torch.zeros(()))
        if method in ("hierarchy","threshold"):
            low = v<.5
            self.low = fit(x[low],y[low],s,"ce",2)
            self.high = fit(x[~low],y[~low]-2,s,"ce",4)
        else:
            self.flat = fit(x,y,s,method,6)

    def forward(self,x,v):
        x = x[:,:11]
        if hasattr(self,"flat"):
            return self.flat(x).softmax(1)
        z = self.low(x)
        z[:,1] = z[:,1]+self.shift
        low = (v<.5)[:,None]
        return torch.cat([z.softmax(1)*low,self.high(x).softmax(1)*~low],1)


class Policy:
    def __init__(self,net,head):
        self.net,self.head = net,head

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        p,prior,obs = self.net.encode_candidates(pose,raw,actors)
        z = self.net.model(obs,prior)[0].logits
        x,v = inputs(raw,actors)
        return plan(p,z,v,self.head(x,v))


def evaluate(path,s):
    assert s in SEEDS
    torch.set_num_threads(2)
    train = data(TRAIN[:3])
    cx,cv,cy = data(TRAIN[3:])
    x,v,y = data(["dev"])
    c,d = read(["dev"]),load("dev")
    ids = [set(read(parts)["parent"]) for parts in (TRAIN[:3],TRAIN[3:],["dev"])]
    assert list(map(len,ids))==[90,30,30] and len(set.union(*ids))==150
    np.testing.assert_array_equal(c["parent"],d["parent"])
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    net = load_student(layers,d["parent"],s,"student")
    p,z,_,truth = batch(c,s)
    out = dict(T=d["T"],split=digest(),y=y.numpy())
    with np.load(DIR/f"long_eval_{s}.npz") as old:
        assert old["split"].item()==digest()
        np.testing.assert_array_equal(d["T"],old["T"])
        for k in ("ade",*METRICS):
            out["student/"+k] = old["student/"+k]
    if "--resume" in sys.argv and (DIR/f"ib_{s}.npz").exists():
        with np.load(DIR/f"ib_{s}.npz") as saved:
            for k in out:
                np.testing.assert_array_equal(saved[k],out[k])
            out.update(dict(saved))
    for m in ("hierarchy","threshold","sample","ce","weighted","focal"):
        if all(m+"/"+k in out for k in ("ade","q",*METRICS)):
            continue
        head = Head(train,s,m)
        with torch.no_grad():
            if m=="threshold":
                low = cv<.5
                prob = head(cx,cv)[low,1].numpy()
                target = cy[low].numpy()==1
                t = cutoff(prob,target)
                head.shift.fill_(-torch.logit(torch.tensor(t),eps=1e-6).item())
                out["cal"] = [t,target.sum(),(~target).sum(),(prob[target]>=t).mean(),(prob[~target]>=t).mean()]
            q = head(x,v)
            out[m+"/q"] = q.numpy()
            out[m+"/ade"] = (plan(p,z,v,q)-truth).norm(dim=-1).mean(1).numpy()
        torch.save(dict(seed=s,method=m,split=digest(),state=head.state_dict()),DIR/f"ib_{m}_{s}.pt")
        trace = run(Policy(net,head),"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
        result = stats(trace,d,rings)
        for k in METRICS:
            out[m+"/"+k] = result[k]
        print(s,m,float((q[y==1].argmax(1)==1).float().mean()),result["mean_error"].mean(),flush=True)
        np.savez(DIR/f"ib_{s}.npz",**out)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),int(sys.argv[2]))
