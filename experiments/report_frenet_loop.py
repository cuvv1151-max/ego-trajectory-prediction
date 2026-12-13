"""Validate corrected checkpoints, common replay inputs and six-second outcomes."""
import hashlib
import csv
import numpy as np
from experiments.corridor import masks,episodes,SEEDS,OUT,save,align
from experiments.evaluate_temporal import paired
from experiments.report_corridor import METRICS
from src.features.frenet import MODES


def collect(city,rows,pairs,activity):
    d = episodes(city)
    g = masks(d)
    with np.load(OUT/f"corridor_initial_{city}.npz") as z:
        np.testing.assert_array_equal(z["idx"],d["idx"])
        g["filled"] = z["info"][:,0]>0
        g["slowing_filled"] = g["slowing"] & g["filled"]
        for key in ("junction","slow_track","red_stop"):
            g[key] = z[key]
    scores = {}
    for seed in SEEDS:
        ref = "student_dev" if city=="dev" else "boston_student"
        with np.load(OUT/f"{ref}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"],d["idx"])
            base = z["trace"]
        with np.load(OUT/f"brake_{city}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"],d["idx"])
            scores["student",seed] = {k:z["student/"+k] for k in METRICS}
        for mode in MODES:
            file = OUT/f"frenet_head_{mode}_{seed}.pt"
            with np.load(OUT/f"corrected_{mode}_{city}_{seed}.npz") as z:
                assert z["checkpoint"].item()==hashlib.sha256(file.read_bytes()).hexdigest()
                np.testing.assert_array_equal(z["idx"],d["idx"])
                trace,active = z["trace"],z["active"]
                assert active.shape==(12,len(base))
                np.testing.assert_array_equal(active[0],g["filled"])
                inactive = ~active.any(0)
                np.testing.assert_allclose(trace[inactive],base[inactive],rtol=0,atol=1e-5)
                scores[mode,seed] = {k:z[k] for k in METRICS}
                activity.append([city,mode,seed,active[0].sum(),active.any(0).sum(),active.sum()])
            xy = align(trace,d["times"][:,4:])[:,:,:2]
            error = np.linalg.norm(xy[:,1:]-d["poses"][:,5:,:2],axis=2)
            np.testing.assert_allclose(error.mean(1),scores[mode,seed]["mean_error"])
            np.testing.assert_allclose(error[:,-1],scores[mode,seed]["final_error"])
            np.testing.assert_array_equal(np.linalg.norm(xy-xy[:,:1],axis=2).max(1)>=2,
                                          scores[mode,seed]["reaches_2m"])
    for name in ("student",*MODES):
        scores[name,"mean"] = {k:np.mean([scores[name,s][k] for s in SEEDS],0) for k in METRICS}
    for group,mask in g.items():
        if not mask.any():
            continue
        parents = d["parent"][mask]
        for (name,seed),metrics in scores.items():
            for k,v in metrics.items():
                rows.append([city,name,seed,group,k,len(parents),len(set(parents)),v[mask].mean()])
        for m,ref in (("cartesian","student"),("frenet","student"),("frenet","cartesian")):
            for k in METRICS:
                diff = scores[m,"mean"][k][mask]-scores[ref,"mean"][k][mask]
                pairs.append([city,m,ref,group,k,*paired(diff,parents)])


if __name__=="__main__":
    rows,pairs,activity = [],[],[]
    for city in ("dev","boston"):
        collect(city,rows,pairs,activity)
    with open("results/corridor_scores.csv") as f:
        previous = {(r["city"],r["seed"],r["subset"],r["metric"]):float(r["value"])
                    for r in csv.DictReader(f) if r["model"]=="student"}
    for city,model,seed,group,k,_,_,v in rows:
        if model=="student":
            np.testing.assert_allclose(v,previous[city,str(seed),group,k],atol=1e-10)
    save("frenet_loop_activity","city model seed initial ever decisions",activity)
    save("frenet_loop_scores","city model seed subset metric episodes drives value",rows)
    save("frenet_loop_pairs","city model reference subset metric delta low high drives_lower",pairs)
