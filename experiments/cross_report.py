"""Paired seed-averaged Boston development results."""
import numpy as np
from experiments.cross_attention import ALL, DIR, SEEDS, read, load, digest, METRICS
from experiments.bottleneck import labels, paired, save


def main():
    d,c = load("dev"),read(["dev"])
    g = labels(d,c)
    values,weights = {},[]
    for s in SEEDS:
        with np.load(DIR/f"round2_{s}.npz") as z:
            assert z["split"].item()==digest()
            np.testing.assert_array_equal(z["T"],d["T"])
            for mode in ALL:
                for k in ("ade",*METRICS):
                    v = z[mode+"/"+k]
                    assert np.isfinite(v).all()
                    values.setdefault((mode,k),[]).append(v)
            for name in ("multi","slow_multi"):
                tv = z["tv"][g[name]]
                weights.append([s,name,len(tv),tv.mean(),np.median(tv),np.quantile(tv,.9)])
    rows,contrasts = [],[]
    for name in ("all","start","hold","stop","slowing","turn","multi","slow_multi"):
        mask = g[name]
        for k in ("ade",*METRICS):
            if k=="reaches_2m" and name not in ("start","hold"):
                continue
            avg = {}
            for m in ALL:
                v = np.asarray(values[m,k],dtype=float)[:,mask]
                avg[m] = v.mean(0)
                for seed,y in zip((*SEEDS,"mean"),[*v,avg[m]]):
                    rows.append([name,k,m,seed,len(y),y.mean()])
                if m=="cross":
                    for ref in ALL[:-1]:
                        diff = avg[m]-avg[ref]
                        contrasts.append([name,k,m,ref,*paired(diff,d["parent"][mask])])
    save("cross_scores","subset metric mode seed n value",rows)
    save("cross_pairs","subset metric mode ref delta lo hi lower_drives",contrasts)
    save("cross_weights","seed subset n mean_tv median_tv p90_tv",weights)


if __name__=="__main__":
    main()
