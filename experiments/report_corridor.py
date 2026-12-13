"""Check both replay variants against the original student on identical episodes."""
import csv
import numpy as np
from experiments.corridor import masks,episodes,SEEDS,OUT,save,align
from experiments.evaluate_temporal import paired

METRICS = ("mean_error","final_error","overlap","off_map","reaches_2m")


def summarize(city,rows,pairs,activity):
    d = episodes(city)
    g = masks(d)
    with np.load(OUT/f"corridor_initial_{city}.npz") as z:
        np.testing.assert_array_equal(z["idx"],d["idx"])
        g["empty"] = z["empty"]
        g["filled"] = z["info"][:,0]>0
        g["slowing_empty"] = g["slowing"] & g["empty"]
        g["slowing_filled"] = g["slowing"] & g["filled"]
        for k in ("junction","slow_track","red_stop","approach"):
            g[k] = z[k]
    scores = {}
    for seed in SEEDS:
        ref = "student_dev" if city=="dev" else "boston_student"
        with np.load(OUT/f"{ref}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"],d["idx"])
            base = z["trace"]
        with np.load(OUT/f"brake_{city}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"],d["idx"])
            scores["student",seed] = {k:z["student/"+k] for k in METRICS}
        for name in ("corridor","moving"):
            with np.load(OUT/f"{name}_{city}_{seed}.npz") as z:
                np.testing.assert_array_equal(z["idx"],d["idx"])
                trace, active = z["trace"],z["log"][:,:,0]>0
                assert len(active)==12
                np.testing.assert_allclose(trace[~active.any(0)],base[~active.any(0)],atol=1e-5)
                scores[name,seed] = {k:z[k] for k in METRICS}
                activity.append([city,name,seed,active[0].sum(),active.any(0).sum(),active.sum()])
            xy = align(trace,d["times"][:,4:])[:,:,:2]
            err = np.linalg.norm(xy[:,1:]-d["poses"][:,5:,:2],axis=2)
            np.testing.assert_allclose(err.mean(1),scores[name,seed]["mean_error"])
            np.testing.assert_array_equal(np.linalg.norm(xy-xy[:,:1],axis=2).max(1)>=2,
                                          scores[name,seed]["reaches_2m"])
    for name in ("student","corridor","moving"):
        scores[name,"mean"] = {k:np.mean([scores[name,s][k] for s in SEEDS],0) for k in METRICS}
    for group,mask in g.items():
        if not mask.any():
            continue
        parents = d["parent"][mask]
        for (name,seed),metrics in scores.items():
            for k,v in metrics.items():
                rows.append([city,name,seed,group,k,len(parents),len(set(parents)),v[mask].mean()])
        for m,ref in (("corridor","student"),("moving","student"),("moving","corridor")):
            for k in METRICS:
                diff = scores[m,"mean"][k][mask]-scores[ref,"mean"][k][mask]
                pairs.append([city,m,ref,group,k,*paired(diff,parents)])


if __name__=="__main__":
    rows,pairs,activity,audit = [],[],[],[]
    offsets = []
    for city in ("train","dev","boston"):
        with (OUT/f"corridor_audit_{city}.csv").open() as f:
            header,*items = csv.reader(f)
            audit.extend(items)
        with (OUT/f"corridor_offsets_{city}.csv").open() as f:
            columns,*items = csv.reader(f)
            offsets.extend(items)
        if city!="train":
            summarize(city,rows,pairs,activity)
    save("corridor_offsets"," ".join(columns),offsets)
    save("corridor_audit"," ".join(header),audit)
    save("corridor_activity","city model seed initial ever decisions",activity)
    save("corridor_scores","city model seed subset metric episodes drives value",rows)
    save("corridor_paired","city model reference subset metric delta low high drives_lower",pairs)
