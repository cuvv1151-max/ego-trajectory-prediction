"""Boston slices and paired whole-drive intervals, with trace checks."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from experiments.boston import data
from experiments.prepare_boston import ROOT
from experiments.holdout import SEEDS, MODELS, LOCK, OUT
from experiments.evaluate_loop import align, off_map
from experiments.evaluate_progress import groups
from experiments.evaluate_multimodal import save
from experiments.evaluate_temporal import paired
from src.features.hdmap import read_map, match
from src.features.signals import SignalContext


def report(path):
    d = data()
    layers = read_map(path)
    pose = d["poses"][:,4]
    road, geo, count, _ = match(pose[:,:2], pose[:,2], *layers[:3])
    lights = SignalContext(path, layers, ROOT/"signals.npz", d)
    feat = lights.features(pose, 0)
    valid = {k for exits, _ in lights.stops.values() for k in exits}
    with np.load(ROOT/"signals.npz") as z:
        c = z["connector"]
    logged = off_map(d["poses"][:,5:], list(layers[1].values()) + layers[2]).any(1)
    rows = dict(scenes=int(d["total"]), episodes=len(road), drives=len(set(d["parent"])),
                lane_match=int((road!=0).sum()), unique_polygon=int((count==1).sum()),
                logged_off_map=logged.sum(), approach=int(feat[:,0].sum()),
                red=int(feat[:,2].sum()), green=int(feat[:,3].sum()),
                connectors=len(set(c)), unsupported=len(set(c)-valid),
                signal_rows=len(c), unused_rows=(~np.isin(c,list(valid))).sum())
    print(rows, flush=True)
    masks = groups(d)
    masks["junction"] = geo[:,5] > 0
    def speed(i,j):
        return (np.linalg.norm(d["poses"][:,j,:2]-d["poses"][:,i,:2],axis=1) /
                (d["times"][:,j]-d["times"][:,i]))
    masks["slowing"] = speed(3,4)-speed(29,34)>1
    masks["unmatched"] = road == 0
    runs = {m:{} for m in MODELS}
    for seed in SEEDS:
        with np.load(OUT/f"boston_metrics_{seed}.npz") as z:
            assert z["lock"].item() == hashlib.sha256(LOCK.read_bytes()).hexdigest()
            for key in ("idx","parent"):
                np.testing.assert_array_equal(z[key],d[key])
            for m in MODELS:
                metrics = {k.split("/")[1]:z[k] for k in z if k.startswith(m+"/")}
                with np.load(OUT/f"boston_{m}_{seed}.npz") as trace:
                    np.testing.assert_array_equal(trace["idx"],d["idx"])
                    xy = align(trace["trace"],d["times"][:,4:])[:,:,:2]
                delta = np.linalg.norm(xy[:,1:]-d["poses"][:,5:,:2],axis=2)
                np.testing.assert_allclose(delta.mean(1), metrics["mean_error"])
                np.testing.assert_allclose(delta[:,-1], metrics["final_error"])
                np.testing.assert_array_equal(np.linalg.norm(xy-xy[:,:1],axis=2).max(1)>=2,
                                              metrics["reaches_2m"])
                runs[m][seed] = metrics
    scores, pairs, changes = [], [], []
    for m, r in runs.items():
        r["mean"] = {k:np.mean([r[s][k] for s in SEEDS],0) for k in r[SEEDS[0]]}
        for seed, metrics in r.items():
            for group,g in masks.items():
                for k,v in metrics.items():
                    scores.append([m,seed,group,k,g.sum(),len(set(d["parent"][g])),v[g].mean()])
    a,b = MODELS
    for group,g in masks.items():
        for k,v in runs[b]["mean"].items():
            diff = v[g]-runs[a]["mean"][k][g]
            pairs.append([b,a,group,k,*paired(diff,d["parent"][g])])
            if k in ("reaches_2m","overlap","off_map"):
                for seed in SEEDS:
                    x,y = [runs[m][seed][k][g] for m in MODELS]
                    changes.append([seed,group,k,len(x),int(x.sum()),int(y.sum()),(y>x).sum(),(y<x).sum()])
    save("boston_audit","item count",list(rows.items()))
    save("boston_scores","model seed subset metric episodes drives value",scores)
    save("boston_paired","model reference subset metric delta low high drives_lower",pairs)
    save("boston_changes","seed subset metric episodes student candidate added removed",changes)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
