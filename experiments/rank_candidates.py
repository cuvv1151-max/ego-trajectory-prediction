"""Cross-fit trajectory scorers on development drives, with fixed candidates."""
import hashlib
import numpy as np
import torch
from experiments.train_hdmap import inputs, clear_lead
from experiments.train_joint import OUT, SEEDS
from experiments.evaluate_temporal import paired
from experiments.evaluate_multimodal import save
from src.models.multimodal import distances
from src.models.ranking import Ranker, features


def folds(drives):
    keys = sorted(set(drives),key=lambda s:hashlib.sha256(("rank-v1:"+s).encode()).digest())
    index = {s:i%5 for i,s in enumerate(keys)}
    return np.array([index[s] for s in drives])


def crossfit(feat, ade, drives, seed, name):
    fold = folds(drives)
    costs = torch.full_like(ade,float("nan"))
    for f in range(5):
        fit, test = fold!=f, fold==f
        assert set(drives[fit]).isdisjoint(drives[test]) and test.any()
        x, y = feat[fit], ade[fit]
        mean = x.mean((0,1))
        sd = x.std((0,1),unbiased=False).clamp_min(.01)
        u = ((x-mean)/sd).clamp(-6,6)
        target = y-y.mean(1,keepdim=True)
        torch.manual_seed(seed+f)
        gen = torch.Generator().manual_seed(seed+f)
        model = Ranker(x.size(-1))
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        for _ in range(8):
            for idx in torch.randperm(len(u),generator=gen).split(512):
                loss = (model(u[idx])-target[idx]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            costs[test] = model(((feat[test]-mean)/sd).clamp(-6,6))
        torch.save(dict(state=model.state_dict(),mean=mean,sd=sd,fold=f,seed=seed,variant=name),
                   OUT/f"rank_{name}_{seed}_{f}.pt")
    assert torch.isfinite(costs).all()
    return costs.argmin(1)


def main():
    torch.set_num_threads(3)
    x,a,y,_,groups,drives,road = inputs("dev")
    x = clear_lead(x,groups["removed"])
    y = torch.as_tensor(y,dtype=torch.float32)
    with np.load(OUT/"dev.npz") as d:
        ids = d["T"]
    rows = torch.arange(len(y))
    records = {}
    for seed in SEEDS:
        with np.load(OUT/f"multi_dev_{seed}.npz") as m, np.load(OUT/f"rank_map_{seed}.npz") as h, np.load(OUT/f"one_dev_{seed}.npz") as single:
            for z in (m,h,single):
                np.testing.assert_array_equal(ids,z["T"])
            p,logits,geo,one = [torch.from_numpy(z) for z in
                                 (m["pred"],m["logits"],h["features"],single["pred"])]
        ade,fde = distances(p,y)
        core, interaction, geometry = features(x,a,p,logits,road,geo)
        choices = {"original":logits.argmax(1),"medoid":core[:,:,1].argmin(1),
                   "nearest_one":(p-one).norm(dim=-1).mean(2).argmin(1)}
        for name, social, use_map in [("motion",False,False),("interaction",True,False),
                                       ("full",True,True)]:
            feat = torch.cat([core,interaction*social,geometry*use_map],2)
            choices[name] = crossfit(feat,ade,drives,seed,name)
            print(seed,name,ade[rows,choices[name]].mean().item(),flush=True)
        np.savez(OUT/f"rank_dev_{seed}.npz",T=ids,fold=folds(drives),
                 **{k:v.numpy() for k,v in choices.items()})
        for name,choice in choices.items():
            peak = p[rows,choice].norm(dim=2).amax(1)
            vals = torch.stack([ade[rows,choice],fde[rows,choice],fde[rows,choice]>2,
                                choice==ade.argmin(1),peak<=.5,peak>=2,geo[rows,choice,0],
                                choice!=choices["original"]],1)
            records.setdefault(name,{})[seed] = vals.numpy().astype(float)
    cols = "ADE FDE miss bestADE predicted_hold predicted_start outside changed".split()
    scores,contrasts = [],[]
    for name,runs in records.items():
        runs["mean"] = np.mean(list(runs.values()),0)
        for seed,v in runs.items():
            for label,g in groups.items():
                scores.append([name,seed,label,g.sum(),len(set(drives[g])),*v[g].mean(0)])
    for name,ref in [("full","original"),("full","interaction"),("interaction","motion"),
                     ("full","medoid"),("full","nearest_one"),("medoid","original")]:
        diff = records[name]["mean"]-records[ref]["mean"]
        for label,g in groups.items():
            for j in [0,2,4,5,6]:
                contrasts.append([name,ref,label,cols[j],*paired(diff[g,j],drives[g])])
    save("rank_scores","model seed subset windows drives "+" ".join(cols),scores)
    save("rank_paired","model reference subset metric delta low high drives_lower",contrasts)


if __name__=="__main__":
    main()
