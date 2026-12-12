"""Evaluate final checkpoints and paired cluster-bootstrap differences in metres."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.train_topk import make_model

SEEDS = (17, 37, 73)
MODELS = ("motion", "single", "mean5", "attention5", "time_masked", "time_full")


def load_data(domain, root, original):
    file = dict(nuScenes="topk", mini="topk_external", pittsburgh="pittsburgh")[domain]
    with np.load(root / (file + ".npz")) as z:
        keep = z["val"] if domain == "nuScenes" else slice(None)
        x, a, y, b, dec = [z[k][keep] for k in ("X","A","Y","B","dec")]
        if domain == "nuScenes":
            cluster = z["scene"][keep]
        else:
            with np.load(original / "target.npz") as m:
                if domain == "mini":
                    mask = m["partition"] == "external"
                    cluster = m["parent"][mask]
                    for k, v in zip(("X","Y","B","dec"), (x,y,b,dec)):
                        np.testing.assert_array_equal(m[k][mask].astype(v.dtype), v)
                else:
                    cluster = z["parent"]
                    for k in ("parent","S","T"):
                        assert set(z[k]).isdisjoint(m[k])
    low = np.linalg.norm(x[:,6:8], axis=1) / x[:,11] < .5
    ex = np.linalg.norm(y, axis=2).max(1)
    groups = dict(all=ex>=0, decel=dec, start=low & (ex>=2), hold=low & (ex<=.5))
    return x,a,y,b,groups,cluster


@torch.no_grad()
def error(mode, seed, x, a, y, b, root, original):
    if mode == "motion":
        with np.load(original / f"motion_{seed}.npz") as p:
            u = (x-p["mean"]) / np.maximum(.01,p["std"])
            r = (np.tanh(u @ p["w"] + p["b"]) @ p["u"] + p["c"]) * p["scale"]
    else:
        folder = "temporal" if mode.startswith("time_") else "cpu256"
        p = torch.load(root / folder / f"{mode}_{seed}.pt", map_location="cpu", weights_only=True)
        assert (p["mode"],p["seed"],p["epochs"]) == (mode,seed,30)
        model = make_model(mode)
        model.load_state_dict(p["state"])
        model.eval()
        u = (torch.as_tensor(x,dtype=torch.float32)-p["mu"])/p["sd"]
        cars = torch.as_tensor(a,dtype=torch.float32)
        r = torch.cat([model(u[i:i+1024],cars[i:i+1024]) for i in range(0,len(x),1024)])
        r = (r.view(-1,6,2)*p["scale"]).numpy()
    e = np.linalg.norm(b + r.reshape(-1,6,2) - y, axis=2)
    assert np.isfinite(e).all()
    return np.stack([e.mean(1),e[:,-1]],1).astype(float)


def paired(diff, cluster):
    labels, ix = np.unique(cluster,return_inverse=True)
    totals = np.bincount(ix,weights=diff)
    counts = np.bincount(ix)
    draws = np.random.default_rng(20261212).integers(len(labels),size=(5000,len(labels)))
    boot = totals[draws].sum(1)/counts[draws].sum(1)
    return [diff.mean(), *np.quantile(boot,[.025,.975]), int((totals<0).sum())]


def main(root, original):
    torch.set_num_threads(3)
    metrics, comparisons = [], []
    for domain in ("nuScenes","mini","pittsburgh"):
        x,a,y,b,groups,cluster = load_data(domain,root,original)
        means = {}
        for mode in MODELS:
            errs = {s:error(mode,s,x,a,y,b,root,original) for s in SEEDS}
            means[mode] = np.mean(list(errs.values()),0)
            for seed, e in [*errs.items(),("mean",means[mode])]:
                for label, mask in groups.items():
                    metrics.append([domain,mode,seed,label,mask.sum(),len(set(cluster[mask])),
                                    *e[mask].mean(0)])
            print(domain,mode,[round(means[mode][m,0].mean().item(),5) for m in groups.values()],flush=True)
        for ref in ("time_masked","motion","attention5","mean5"):
            for label, mask in groups.items():
                d = (means["time_full"]-means[ref])[mask,0]
                comparisons.append([domain,"time_full",ref,label,len(d),len(set(cluster[mask])),
                                    *paired(d,cluster[mask])])
    for name,header,rows in [
        ("temporal_scores","domain model seed subset windows clusters ADE FDE",metrics),
        ("temporal_paired","domain model reference subset windows clusters delta_ADE low high clusters_improved",comparisons)]:
        with (root / (name+".csv")).open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(rows)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
