"""Score closed-loop rollouts only after all control decisions are complete."""
from pathlib import Path
import sys
import numpy as np
from src.evaluation.replay import contacts, off_map, align, measure
from src.features.hdmap import read_map
from experiments.train_joint import OUT, SEEDS
from experiments.evaluate_temporal import paired
from experiments.evaluate_multimodal import save


def main(path):
    _,areas,junctions,_ = read_map(path)
    rings = list(areas.values())+junctions
    with np.load(OUT/"replay.npz") as d:
        truth,times = d["poses"][:,4:], d["times"][:,4:]
        boxes,offsets,idx,drives = [d[k] for k in ("boxes","offsets","idx","parent")]
    assert times.min()==0 and times.max()<=6.
    log = measure(truth,truth,boxes,offsets,rings)
    print("logged", {k:v.mean().item() for k,v in log.items()},flush=True)
    print("initial overlaps",contacts(truth,boxes,offsets)[:,0].sum(),flush=True)
    runs = {"logged":{"mean":log}}
    for seed in SEEDS:
        with np.load(OUT/f"loop_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"],idx)
            for k in ("coast","one","original","ranked"):
                if k=="coast" and seed!=SEEDS[0]:
                    continue
                trace = z[k]
                pose = align(trace,times)
                vals = measure(pose,truth,boxes,offsets,rings,trace)
                runs.setdefault(k,{})[seed] = vals
        print("Scored",seed,flush=True)
    rows, pairs = [],[]
    for k,r in runs.items():
        if "mean" not in r:
            r["mean"] = {key:np.mean([v[key] for v in r.values()],0) for key in r[SEEDS[0]]}
        for seed,vals in r.items():
            for metric,values in vals.items():
                rows.append([k,seed,metric,len(idx),len(set(drives)),values.mean()])
        print(k, {key:round(v.mean().item(),5) for key,v in r["mean"].items()})
    for ref in ("one","original","coast"):
        for metric,values in runs["ranked"]["mean"].items():
            diff = values-runs[ref]["mean"][metric]
            pairs.append([ref,metric,*paired(diff,drives)])
    save("loop_scores","model seed metric episodes drives value",rows)
    save("loop_paired","reference metric ranked_minus_ref low high drives_lower",pairs)


if __name__=="__main__":
    main(Path(sys.argv[1]))
