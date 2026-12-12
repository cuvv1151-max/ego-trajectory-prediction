"""Score closed-loop rollouts only after all control decisions are complete."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from src.models.bicycle import DT, intersects
from src.features.hdmap import read_map, inside
from experiments.train_joint import OUT, SEEDS
from experiments.evaluate_temporal import paired
from experiments.evaluate_multimodal import save


def contacts(pose,boxes,offsets):
    # Pair each actor with the corresponding ego at the same log timestamp.
    rows = np.repeat(np.arange(len(offsets)-1),np.diff(offsets))
    delta = rows%65-4
    keep = delta>=0
    keep_indices = np.flatnonzero(keep)
    scene = rows[keep]//65
    tick = delta[keep]
    hit = np.zeros(pose.shape[:2],bool)
    for chunk in np.array_split(np.arange(len(scene)),12):
        i,j = scene[chunk],tick[chunk]
        yes = intersects(pose[i,j],boxes[keep_indices[chunk],1:])
        hit[i[yes],j[yes]] = True
    return hit


def off_map(pose,rings):
    tree = cKDTree(pose[:,:,0:2].reshape(-1,2))
    covered = np.zeros(len(tree.data),bool)
    for ring in rings:
        covered[inside(tree,ring)] = True
    return ~covered.reshape(pose.shape[:2])


def align(trace,times):
    j = np.minimum(np.floor(times/DT).astype(int),trace.shape[1]-2)
    i = np.arange(len(trace))[:,None]
    return trace[i,j,:3]+(times/DT-j)[:,:,None]*(trace[i,j+1,:3]-trace[i,j,:3])


def measure(pose,truth,boxes,offsets,rings,trace=None):
    hit = contacts(pose,boxes,offsets)
    off = off_map(pose,rings)
    d = np.linalg.norm(pose[:,1:,:2]-truth[:,1:,:2],axis=2)
    motion = np.linalg.norm(np.diff(pose[:,:,:2],axis=1),axis=2).sum(1)
    recorded = np.linalg.norm(np.diff(truth[:,:,:2],axis=1),axis=2).sum(1)
    # Closest recorded waypoint at rollout end, capped at the logged length.
    last = np.linalg.norm(truth[:,:,:2]-pose[:,-1:,:2],axis=2).argmin(1)
    arc = np.cumsum(np.linalg.norm(np.diff(truth[:,:,:2],axis=1),axis=2),axis=1)
    progress = np.column_stack([np.zeros(len(last)),arc])[np.arange(len(last)),last]
    out = dict(overlap=hit[:,1:].any(1),off_map=off[:,1:].any(1),
               mean_error=d.mean(1),final_error=d[:,-1],distance=motion,
               progress=progress,shortfall=recorded-progress)
    if trace is not None:
        out.update(accel_rms=np.sqrt((trace[:,1:,5]**2).mean(1)),
                   jerk_rms=np.sqrt(((np.diff(trace[:,:,5],axis=1)/DT)**2).mean(1)))
    return {k:v.astype(float) for k,v in out.items()}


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
