"""Paired contrasts on complete Boston development drives."""
import numpy as np
from experiments.route_gate import MODES, DIR, SEEDS, METRICS, load, read, digest
from experiments.bottleneck import labels, paired, save


def main():
    d = load("dev")
    g = labels(d,read(["dev"]))
    obs = {}
    for s in SEEDS:
        with np.load(DIR/f"rg_{s}.npz") as z:
            assert z["split"].item()==digest()
            np.testing.assert_array_equal(z["T"],d["T"])
            for m in MODES:
                for k in ("ade","top","mass",*METRICS):
                    a = z[m+"/"+k]
                    assert a.shape==(len(d["T"]),) and np.isfinite(a).all()
                    obs.setdefault((m,k),[]).append(a)
    rows,pairs,changes = [],[],[]
    for name in ("all","turn","slowing","stop","hold","start","multi"):
        mask = g[name]
        for k in ("ade","top","mass",*METRICS):
            if k=="reaches_2m" and name not in ("start","hold"):
                continue
            avg = {}
            for m in MODES:
                a = np.asarray(obs[m,k],float)[:,mask]
                avg[m] = a.mean(0)
                for s,v in zip((*SEEDS,"mean"),[*a,avg[m]]):
                    rows.append([name,k,m,s,len(v),v.mean()])
                for ref in MODES[:MODES.index(m)]:
                    diff = avg[m]-avg[ref]
                    pairs.append([name,k,m,ref,*paired(diff,d["parent"][mask])])
                if k=="reaches_2m":
                    base = np.asarray(obs["student",k],float)[:,mask]
                    for s,v in zip(SEEDS,a-base):
                        changes.append([name,m,s,len(v),int((v>0).sum()),int((v<0).sum())])
    save("gate_scores","subset metric mode seed n value",rows)
    save("gate_pairs","subset metric mode ref delta lo hi lower_drives",pairs)
    save("gate_crossings","subset mode seed n added removed",changes)


if __name__=="__main__":
    main()
