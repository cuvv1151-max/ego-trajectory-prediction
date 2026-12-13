"""Matched ablations on frozen student candidates. Never load test partitions."""
import numpy as np
import torch
from torch import nn
from experiments.neighbor_cache import DIR, TRAIN, digest, SEEDS
from experiments.train_distill import blend
from experiments.evaluate_multimodal import save
from experiments.evaluate_temporal import paired

MODES = ("student","single","mean","attention")


class Interaction(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.value = nn.Linear(14,1,bias=False)
        self.key = nn.Linear(14,1,bias=False)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.key.weight)

    def weights(self,x):
        valid = x[:,:,0]>0
        if self.mode=="single":
            valid = valid & (valid.cumsum(1)==1)
        scores = self.key(x).squeeze(-1) if self.mode=="attention" else torch.zeros_like(x[:,:,0])
        return scores.masked_fill(~valid,-1e6).softmax(1)*valid

    def forward(self,pred,logits,x):
        if self.mode=="student":
            return blend(pred,logits.softmax(1))
        value = (self.weights(x)*self.value(x).squeeze(-1)).sum(1,keepdim=True)
        end = pred[:,:,-1,0]
        short = ((end.mean(1,keepdim=True)-end)/3).clamp(-3,3)
        return blend(pred,(logits+(short*value).clamp(-1,1)).softmax(1))


def read(parts):
    batches = []
    for part in parts:
        if part not in (*TRAIN,"dev"):
            raise ValueError(part)
        with np.load(DIR/f"{part}.npz") as z:
            assert z["split"].item()==digest()
            batches.append({k:z[k] for k in z if k!="split"})
    return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}


def groups(d):
    strip,moving,path,same,opp,unknown,count = d["audit"].T
    return dict(all=count>=0,slowing=d["slowing"],start=d["start"],hold=d["hold"],
                multi=count>=2,slow_multi=(count>=2)&d["slowing"],
                missing=(strip==0)&(path==1),discordant=(strip==1)&(path==1)&(same==0))


def coverage(name,d):
    strip,moving,path,same,opp,unknown,count = d["audit"].T
    flags = [strip,path,same,(1-strip)*path,(1-strip)*path*moving,strip*path*(1-same),
             strip*(1-path),opp,count>0,count>=2]
    return [[name,k,int(g.sum()),*[int(f[g].sum()) for f in flags]] for k,g in groups(d).items()]


def batch(d,s):
    return [torch.from_numpy(d[k]) for k in (f"pred{s}",f"logits{s}","ctx","truth")]


def report(prefix,d,runs):
    rows,pairs = [],[]
    for metric,by_mode in runs.items():
        avg = {m:np.mean(v,axis=0,dtype=float) for m,v in by_mode.items()}
        for k,g in groups(d).items():
            if not g.any():
                continue
            for m,v in by_mode.items():
                for seed,y in zip((*SEEDS,"mean"),[*v,avg[m]]):
                    assert np.isfinite(y).all()
                    rows.append([metric,k,m,seed,g.sum(),y[g].mean()])
                for ref in MODES[:MODES.index(m)]:
                    pairs.append([metric,k,m,ref,*paired((avg[m]-avg[ref])[g],d["parent"][g])])
    save(prefix+"_scores","metric subset mode seed n value",rows)
    save(prefix+"_pairs","metric subset mode ref delta lo hi drives_lower",pairs)


def main():
    torch.set_num_threads(2)
    train,dev = read(TRAIN),read(["dev"])
    assert set(train["parent"]).isdisjoint(dev["parent"])
    save("neighbors_coverage","split subset n strip path same missing moving_missing discordant strip_only opposite any multi",
         coverage("train",train)+coverage("dev",dev))
    runs = {k:{m:[] for m in MODES} for k in ("ade","fde")}
    for s in SEEDS:
        p,l,x,y = batch(train,s)
        pd,ld,xd,yd = batch(dev,s)
        for m in MODES:
            net = Interaction(m)
            if m!="student":
                opt = torch.optim.Adam(net.parameters(),lr=.03)
                for _ in range(100):
                    err = (net(p,l,x)-y).norm(dim=-1).mean()
                    loss = err+.001*sum(w.square().sum() for w in net.parameters())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                torch.save(dict(split=digest(),mode=m,seed=s,state=net.state_dict()),DIR/f"{m}_{s}.pt")
            with torch.no_grad():
                delta = (net(pd,ld,xd)-yd).norm(dim=-1).numpy()
                runs["ade"][m].append(delta.mean(1))
                runs["fde"][m].append(delta[:,-1])
                print(s,m,delta.mean(),flush=True)
    report("neighbors_open",dev,runs)


if __name__=="__main__":
    main()
