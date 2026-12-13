"""Paired drive bootstrap and per-scene coverage diagnostics."""
import numpy as np
from experiments.route_bank import MODES, METRICS, SEEDS, DIR, digest, load, read, labels
from experiments.bottleneck import paired,save


def main():
    d,c = load("dev"),read(["dev"])
    g = labels(d,c)
    obs,counts = {},[]
    for seed in SEEDS:
        with np.load(DIR/f"routes_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"],d["T"])
            assert z["split"].item()==digest()
            counts.append(z["routes"])
            for name in MODES:
                keys = ("best","minfde","miss","top","blend","fde")
                if not name.endswith("4"):
                    keys += METRICS
                for k in keys:
                    v = z[name+"/"+k]
                    assert np.isfinite(v).all()
                    obs.setdefault((k,name),[]).append(v)
            assert np.all(z["map8/best"]<=z["student/best"]+1e-6)
            np.testing.assert_array_equal(z["intent8/best"],z["map8/best"])
    rows,pairs,coverage = [],[],[]
    for name in ("all","turn","slowing","start","hold","multi"):
        mask = g[name]
        for s,v in zip(SEEDS,counts):
            coverage.append([name,s,mask.sum(),(v[mask]>0).sum(),(v[mask]>1).sum()])
        for (metric,m),vs in obs.items():
            if metric=="reaches_2m" and name not in ("start","hold"):
                continue
            vals = np.array(vs,float)[:,mask]
            avg = vals.mean(0)
            for s,r in zip((*SEEDS,"mean"),[*vals,avg]):
                rows.append([name,metric,m,s,len(r),r.mean()])
            for ref in ("student","arc4","arc8","map8"):
                if ref==m or (metric,ref) not in obs:
                    continue
                if ref!="student" and (ref,m) not in (("arc4","map4"),("arc8","map8"),("map8","intent8")):
                    continue
                diff = avg-np.mean(obs[metric,ref],axis=0,dtype=float)[mask]
                pairs.append([name,metric,m,ref,*paired(diff,d["parent"][mask])])
    save("route_scores","subset metric mode seed n value",rows)
    save("route_pairs","subset metric mode ref delta lo hi lower_drives",pairs)
    save("route_coverage","subset seed n mapped multiple",coverage)
    cases = []
    for i in np.flatnonzero(g["turn"]):
        cases.append([str(d["T"][i])[:12],np.mean(np.array(counts)[:,i]),
                      *[np.mean(np.array(obs[k,m])[:,i]) for k in ("best","blend","miss") for m in MODES]])
    save("route_turns","token routes "+" ".join(k+"_"+m for k in ("best","blend","miss") for m in MODES),cases)


if __name__=="__main__":
    main()
