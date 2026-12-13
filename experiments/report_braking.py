"""Verify the frozen comparison, stratify errors and audit initial map failures."""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
from experiments.braking import episodes, MODES, OUT, SEEDS
from experiments.replay_policy import observations
from experiments.prepare_hdmap import filter_lead
from src.features.hdmap import reachable
from experiments.evaluate_progress import groups
from experiments.evaluate_temporal import paired
from experiments.evaluate_multimodal import save
from src.features.hdmap import match, read_map, inside, project


def slices(d, layers):
    pose = d["poses"][:,4]
    road, geo, count, tree = match(pose[:,:2],pose[:,2],*layers[:3])
    masks = groups(d)
    def speed(i,j):
        return (np.linalg.norm(d["poses"][:,j,:2]-d["poses"][:,i,:2],axis=1) /
                (d["times"][:,j]-d["times"][:,i]))
    masks["slowing"] = speed(3,4)-speed(29,34)>1
    masks["junction"] = geo[:,5]>0
    masks["unmatched"] = road==0
    masks["outside"] = count==0
    masks["heading"] = (road==0)&(count>0)
    best = np.full(len(pose),np.inf)
    for k,ring in layers[1].items():
        ids = inside(tree,ring)
        ids = ids[masks["heading"][ids]]
        if len(ids):
            heading = project(layers[0][k],pose[ids,:2])[2]
            diff = np.abs(np.angle(np.exp(1j*(heading-pose[ids,2]))))
            best[ids] = np.minimum(best[ids],np.rad2deg(diff))
    assert np.isfinite(best[masks["heading"]]).all() and (best>=60-1e-6).all()
    np.testing.assert_array_equal(masks["outside"] | masks["heading"],masks["unmatched"])
    # Diagnostic only. A nearby parallel line does not prove lane membership.
    ids = np.flatnonzero(masks["unmatched"])
    nearby = np.zeros(len(road),bool)
    for line in layers[0].values():
        if not len(ids):
            break
        lo,hi = line.min(0)-3,line.max(0)+3
        j = ids[((pose[ids,:2]>=lo)&(pose[ids,:2]<=hi)).all(1)]
        if len(j):
            dist,_,yaw,_,_ = project(line,pose[j,:2])
            rel = np.abs(np.angle(np.exp(1j*(yaw-pose[j,2]))))
            nearby[j] |= (dist<=3)&(rel<np.pi/3)
    masks["nearby"] = nearby
    raw,_ = observations(d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],range(5))
    removed = filter_lead(raw,pose,road,geo,count,layers[1],layers[2],reachable(layers[3],layers[0]))==1
    reason = np.select([-raw[:,6]/raw[:,11]<1,raw[:,12]==0,removed,raw[:,15]==0],
                       ["slow_ego","no_candidate","filtered","no_rate"],default="active")
    for key in ("slow_ego","no_candidate","filtered","no_rate"):
        masks["slowing_"+key] = masks["slowing"] & (reason==key)
    return masks,best,reason


def report(city,path,rows,pairs,audit):
    d = episodes(city)
    masks,best,reason = slices(d,read_map(path))
    results = {}
    for seed in SEEDS:
        with np.load(OUT/f"brake_{city}_{seed}.npz") as z:
            for k in ("idx","parent"):
                np.testing.assert_array_equal(z[k],d[k])
            for mode in MODES:
                assert z[mode+"_hash"].item()==hashlib.sha256((OUT/f"brake_{mode}_{seed}.pt").read_bytes()).hexdigest()
                initial = z[mode+"_active"][0]
                np.testing.assert_array_equal(masks.setdefault("active",initial),initial)
            for m in ("student",*MODES):
                results[m,seed] = {k.split("/")[1]:z[k] for k in z if k.startswith(m+"/")}
    np.testing.assert_array_equal(reason=="active", masks["active"])
    masks["slowing_active"] = masks["slowing"] & masks["active"]
    masks["slowing_other"] = masks["slowing"] & ~masks["active"]
    old = "boston_scores" if city=="boston" else "calibration_scores"
    with open("results/"+old+".csv") as f:
        for r in csv.DictReader(f):
            if r["model"]=="student" and r["seed"]!="mean" and r["subset"] in masks:
                v = results["student",int(r["seed"])][r["metric"]][masks[r["subset"]]]
                np.testing.assert_allclose(v.mean(),float(r["value"]),atol=1e-8)
    for m in ("student",*MODES):
        results[m,"mean"] = {k:np.mean([results[m,s][k] for s in SEEDS],0)
                             for k in results[m,SEEDS[0]]}
    for subset,g in masks.items():
        angles = best[g & masks["heading"]]
        audit.append([city,subset,g.sum(),len(set(d["parent"][g])),(g&masks["junction"]).sum(),
                      (g&masks["active"]).sum(),np.median(angles) if len(angles) else ""])
        if not g.any():
            continue
        drives = d["parent"][g]
        for (model,seed),metrics in results.items():
            for k in ("mean_error","final_error","overlap","off_map","reaches_2m"):
                rows.append([city,model,seed,subset,k,g.sum(),len(set(drives)),metrics[k][g].mean()])
        for m,ref in (("motion","student"),("timing","student"),("timing","motion")):
            for k in ("mean_error","final_error","overlap","off_map","reaches_2m"):
                diff = (results[m,"mean"][k]-results[ref,"mean"][k])[g]
                pairs.append([city,m,ref,subset,k,*paired(diff,drives)])


if __name__ == "__main__":
    rows,pairs,audit,train = [],[],[],[]
    for city,path in zip(("dev","boston"),sys.argv[1:]):
        report(city,Path(path),rows,pairs,audit)
    assert {r[0] for r in rows}=={"dev","boston"}
    for seed in SEEDS:
        with (OUT/f"brake_train_{seed}.csv").open() as f:
            header,*records=csv.reader(f)
            train.extend(records)
    save("brake_training"," ".join(header),train)
    save("brake_scores","city model seed subset metric episodes drives value",rows)
    save("brake_paired","city model reference subset metric delta low high drives_lower",pairs)
    save("brake_audit","city subset episodes drives junction active median_rejected_angle_deg",audit)
