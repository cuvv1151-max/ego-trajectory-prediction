"""Matched replay of a fourfold increase in the progress coefficient."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.train_ppo import Selector, read_replay, OUT, SEEDS, verified, WEIGHTS
from experiments.evaluate_multimodal import save
from experiments.evaluate_loop import measure, align
from experiments.evaluate_temporal import paired
from src.features.hdmap import read_map
from src.models.ppo import ActorCritic


def groups(d):
    xy = d["poses"][:,:, :2]
    v = np.linalg.norm(xy[:,4]-xy[:,3],axis=1)/(-d["times"][:,3])
    peak = np.linalg.norm(xy[:,4:]-xy[:,4:5],axis=2).max(1)
    low = v < .5
    masks = dict(start=low & (peak>=2), hold=low & (peak<=.5),
                 creep=low & (peak>.5) & (peak<2), moving=~low)
    assert (np.sum(list(masks.values()),axis=0)==1).all()
    return dict(all=np.ones(len(v),bool),**masks)


def compare(path):
    torch.set_num_threads(3)
    d = read_replay("dev")
    drives = d["parent"]
    with np.load(OUT/"ppo_train.npz") as train:
        assert set(train["parent"]).isdisjoint(drives)
        assert set(train["T"]).isdisjoint(d["T"])
    with Path("results/ppo_scores.csv").open() as f:
        old = {(r["model"],r["seed"],r["metric"]):float(r["value"]) for r in csv.DictReader(f)}
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    packs = [torch.load(OUT/f"ppo_v2_{s}.pt",weights_only=True,map_location="cpu") for s in SEEDS]
    runs = {}
    for seed,pack in zip(SEEDS,packs):
        assert (pack["seed"],pack["updates"],pack["digest"]) == (seed,6,verified())
        assert pack["progress_weight"] == WEIGHTS["ppo_v2"]
        model = ActorCritic(pack["width"])
        model.load_state_dict(pack["state"])
        policy = Selector(layers,drives,seed,model.eval())
        sim = policy.rollout(d,"greedy")
        np.savez(OUT/f"ppo_v2_dev_{seed}.npz",idx=d["idx"],trace=sim)
        with np.load(OUT/f"ppo_dev_{seed}.npz") as a, np.load(OUT/f"loop_{seed}.npz") as b:
            for z in (a,b):
                np.testing.assert_array_equal(d["idx"],z["idx"])
            for name,trace in [("ppo",a["trace"]),("ranked",b["ranked"]),("ppo_v2",sim)]:
                np.testing.assert_allclose(trace[:,0],sim[:,0])
                pose = align(trace,d["times"][:,4:])
                vals = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],rings,trace)
                if name!="ppo_v2":
                    for k,v in vals.items():
                        np.testing.assert_allclose(v.mean(),old[name,str(seed),k],atol=1e-8)
                peak = np.linalg.norm(pose[:,:,:2]-pose[:,:1,:2],axis=2).max(1)
                vals["reaches_2m"] = (peak>=2).astype(float)
                vals["stays_within_half_m"] = (peak<=.5).astype(float)
                runs.setdefault(name,{})[seed] = vals
        print(seed,{k:round(float(v.mean()),5) for k,v in vals.items()},flush=True)

    masks = groups(d)
    scores, pairs = [], []
    for name,r in runs.items():
        r["mean"] = {k:np.mean([m[k] for m in r.values()],0) for k in r[SEEDS[0]]}
        for seed,metrics in r.items():
            for group,g in masks.items():
                for k,v in metrics.items():
                    scores.append([name,seed,group,k,g.sum(),len(set(drives[g])),v[g].mean()])
    for ref in ("ppo","ranked"):
        for group,g in masks.items():
            for k,v in runs["ppo_v2"]["mean"].items():
                delta = v[g] - runs[ref]["mean"][k][g]
                pairs.append([ref,group,k,*paired(delta,drives[g])])
    save("ppo_v2_scores","model seed subset metric episodes drives value",scores)
    save("ppo_v2_paired","reference subset metric delta low high drives_lower",pairs)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
