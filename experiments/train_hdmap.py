"""Matched Pittsburgh fine-tuning and a separate inference-time topology ablation."""
import csv
import numpy as np
import torch
from torch import nn
from experiments.evaluate_joint import load
from experiments.train_joint import OUT, SEEDS, checkpoint, make_model
from experiments.evaluate_temporal import paired


def inputs(part):
    x,a,y,b,groups,cluster = load(part)
    with np.load(OUT/("map_"+part+".npz")) as f, np.load(OUT/(part+".npz")) as z:
        np.testing.assert_array_equal(f["T"], z["T"])
        features = torch.from_numpy(f["F"])
        groups["junction"] = f["F"][:,5].astype(bool)
        groups["removed"] = f["state"]==1
    return x,a,y,b,groups,cluster,features


def clear_lead(x, removed):
    result = x.clone()
    result[removed,12:17] = 0
    result[removed,19:21] = 0
    return result


def expand(pack):
    model = make_model("time_full")
    model.load_state_dict(pack["state"])
    old = model.query[0]
    new = nn.Linear(28,48)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:,:21].copy_(old.weight)
        new.bias.copy_(old.bias)
    model.query[0] = new
    return model


@torch.inference_mode()
def predict(model, x, a, scale, b, y):
    model.eval()
    r = torch.cat([model(x[i:i+1024],a[i:i+1024]) for i in range(0,len(x),1024)])
    err = np.linalg.norm(b+(r.view(-1,6,2)*scale).numpy()-y,axis=2)
    assert np.isfinite(err).all()
    return np.column_stack([err.mean(1),err[:,-1]])


def main():
    torch.set_num_threads(3)
    x,a,y,b,_,_,f = inputs("train")
    vx,va,vy,vb,groups,cluster,vf = inputs("dev")
    mean = f.mean(0)
    std = f.std(0,unbiased=False).clamp_min(.01)
    changed = groups["removed"]
    errors = {}
    for seed in SEEDS:
        pack = checkpoint("mixed",seed)
        scale = pack["scale"]
        target = (torch.tensor(y-b,dtype=torch.float32)/scale).flatten(1)
        for name in ("control","geometry"):
            torch.manual_seed(seed)
            model = expand(pack)
            opt = torch.optim.Adam(model.parameters(),lr=.0002)

            def encode(raw, geo):
                z = ((geo-mean)/std).clamp(-5,5) if name=="geometry" else torch.zeros_like(geo)
                return torch.cat([(raw-pack["mu"])/pack["sd"],z],1)

            u = encode(x,f)
            order = torch.randperm(len(x),generator=torch.Generator().manual_seed(seed))
            for idx in order.split(256):
                opt.zero_grad(set_to_none=True)
                loss = (model(u[idx],a[idx])-target[idx]).square().mean()
                loss.backward()
                opt.step()
            base = predict(model,encode(vx,vf),va,scale,vb,vy)
            masked = base.copy()
            masked[changed] = predict(model,encode(clear_lead(vx,changed)[changed],vf[changed]),
                                      va[changed],scale,vb[changed],vy[changed])
            errors.setdefault(name,{})[seed] = base
            errors.setdefault(name+"_filter",{})[seed] = masked
            torch.save(dict(state=model.state_dict(),mu=pack["mu"],sd=pack["sd"],scale=scale,
                            map_mean=mean,map_std=std,variant=name,seed=seed,digest=pack["digest"]),
                       OUT/f"hdmap_{name}_{seed}.pt")
            print(name,seed,base.mean(0),flush=True)
    with (OUT/"hdmap_scores.csv").open("w",newline="") as file:
        w = csv.writer(file)
        w.writerow("model seed subset windows drives ADE FDE".split())
        for name,runs in errors.items():
            runs["mean"] = np.mean(list(runs.values()),0)
            for seed,e in runs.items():
                for label,m in groups.items():
                    w.writerow([name,seed,label,m.sum(),len(set(cluster[m])),*e[m].mean(0)])
    with (OUT/"hdmap_paired.csv").open("w",newline="") as file:
        w = csv.writer(file)
        w.writerow("model ref subset windows drives delta_ADE low high improved_drives improved_windows".split())
        for name,ref in [("geometry","control"),("geometry_filter","geometry"),
                         ("control_filter","control"),("geometry_filter","control")]:
            for label,m in groups.items():
                diff = (errors[name]["mean"]-errors[ref]["mean"])[m,0]
                w.writerow([name,ref,label,len(diff),len(set(cluster[m])),*paired(diff,cluster[m]),
                            (diff<0).sum()])


if __name__ == "__main__":
    main()
