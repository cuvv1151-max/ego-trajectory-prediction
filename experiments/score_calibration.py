"""Post-hoc scoring on frozen Boston train and dev candidates."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from experiments.neighbor_attention import DIR, TRAIN, read, batch, SEEDS, digest, blend
from experiments.multicity_eval import ROOT, load, read_map, load_student, run, stats

MODES = ("student","fixed","adaptive","ade_head","rank","joint")
KEYS = ("mean_error","final_error","overlap","off_map","reaches_2m")


def features(p,z):
    end = p[:,:,-1]
    centered = end-end.mean(1,keepdim=True)
    # A shared candidate scorer and permutation-invariant temperature inputs.
    x = torch.cat([end/20,centered/5,(p[:,:,-1]-p[:,:,-2])/5,
                   (z-z.mean(1,keepdim=True)).unsqueeze(-1)/3],-1).clamp(-5,5)
    return x,torch.cat([x.mean(1),x.std(1,unbiased=False)],1)


class Scorer(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.temp = nn.Linear(14,1)
        self.rank = nn.Linear(7,1,bias=False)
        for w in self.parameters():
            nn.init.zeros_(w)

    def forward(self,z,x,u):
        t = torch.ones_like(z[:,:1])
        if self.mode=="fixed":
            t = t*2
        if self.mode in ("adaptive","joint"):
            t = 2*torch.exp(self.temp(u).tanh()*np.log(3))
        if self.mode in ("rank","joint","ade_head"):
            z = z+self.rank(x).squeeze(-1).clamp(-2,2)
        return z/t,t


def ranking(scores,errors):
    # All ordered pairs, weighted by the observed ADE difference.
    gap = (errors[:,None,:]-errors[:,:,None]).clamp(min=0,max=2)
    margin = scores[:,:,None]-scores[:,None,:]
    return (gap*torch.relu(.2-margin)).sum()/gap.sum().clamp_min(1e-6)


def fit(mode,data):
    p,z,y,x,u,err = data
    head = Scorer(mode)
    if mode in ("fixed","student"):
        return head
    opt = torch.optim.Adam(head.parameters(),lr=.03)
    for _ in range(100):
        scores,_ = head(z,x,u)
        loss = (blend(p,scores.softmax(1))-y).norm(dim=-1).mean()
        if mode in ("rank","joint"):
            loss = loss+.05*ranking(scores,err)
        loss = loss+.001*sum(w.square().sum() for w in head.parameters())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


def tensors(d,s):
    p,z,_,y = batch(d,s)
    return p,z,y,*features(p,z),(p-y[:,None]).norm(dim=-1).mean(-1)


class Policy:
    def __init__(self,student,head):
        self.student,self.head = student,head

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        p,prior,obs = self.student.encode_candidates(pose,raw,actors)
        z = self.student.model(obs,prior)[0].logits
        scores,_ = self.head(z,*features(p,z))
        return blend(p,scores.softmax(1)).numpy()


def evaluate(path,s):
    assert s in SEEDS
    torch.set_num_threads(2)
    train,dev,d = read(TRAIN),read(["dev"]),load("dev")
    assert set(train["parent"]).isdisjoint(dev["parent"])
    np.testing.assert_array_equal(dev["parent"],d["parent"])
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    net = load_student(layers,d["parent"],s,"student")
    training = tensors(train,s)
    p,z,y,x,u,err = tensors(dev,s)
    data = dict(split=digest(),T=d["T"])
    for mode in MODES:
        head = fit(mode,training)
        with torch.no_grad():
            scores,t = head(z,x,u)
            ade = (blend(p,scores.softmax(1))-y).norm(dim=-1).mean(1)
            top = err[torch.arange(len(p)),scores.argmax(1)]
            data[mode+"/ade"] = ade.numpy()
            data[mode+"/top"] = top.numpy()
            data[mode+"/temperature"] = t[:,0].numpy()
        if mode=="student":
            with np.load(ROOT/f"eval_dev_{s}.npz") as base:
                assert base["split"].item()==digest()
                np.testing.assert_array_equal(d["T"],base["T"])
                for k in KEYS:
                    data[mode+"/"+k] = base["student/"+k]
        else:
            torch.save(dict(mode=mode,seed=s,split=digest(),state=head.state_dict()),DIR/f"score_{mode}_{s}.pt")
            trace = run(Policy(net,head),"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
            v = stats(trace,d,rings)
            for k in KEYS:
                data[mode+"/"+k] = v[k]
        print(s,mode,float(ade.mean()),data[mode+"/mean_error"].mean(),flush=True)
    np.savez(DIR/f"score_{s}.npz",**data)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),int(sys.argv[2]))
