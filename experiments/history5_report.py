"""Paired Boston development evaluation of temporal ablations."""
import sys
import numpy as np
from experiments.history5 import DIR,SEEDS,ALL,NEW,digest,load,read,METRICS
from experiments.longitudinal_report import confusion,rates
from experiments.bottleneck import paired,labels,save


def main(seeds=SEEDS,models=ALL,prefix="history5"):
    d = load("dev")
    g = labels(d,read(["dev"]))
    runs,aux = {},[]
    for s in seeds:
        with np.load(DIR/f"h5_eval_{s}.npz") as a:
            np.testing.assert_array_equal(a["T"],d["T"])
            assert a["split"].item()==digest()
            for m in models:
                for k in ("ade",*METRICS):
                    v = a[m+"/"+k]
                    assert v.shape==(len(d["T"]),) and np.isfinite(v).all()
                    runs.setdefault((m,k),[]).append(v)
                if m in NEW[3:]:
                    cm = confusion(a["label"],a[m+"/cls"])
                    r = rates(cm)
                    aux.append([m,s,cm.trace()/cm.sum(),r[:,2].mean(),r[1,1],r[5,1]])
    for m in models[6:]:
        aux.append([m,"mean",*np.mean([v[2:] for v in aux if v[0]==m],0)])
    scores,details = [],[]
    for name in ("all","start","hold","slowing","turn","multi","stop"):
        mask = g[name]
        for k in ("ade",*METRICS):
            if k=="reaches_2m" and name not in ("start","hold"):
                continue
            avg = {}
            for m in models:
                v = np.array(runs[m,k],float)[:,mask]
                avg[m] = v.mean(0)
                for s,y in zip((*seeds,"mean"),[*v,avg[m]]):
                    scores.append([name,k,m,s,len(y),y.mean()])
                for ref in ALL[:ALL.index(m)]:
                    details.append([name,k,m,ref,*paired(avg[m]-avg[ref],d["parent"][mask])])
    save(prefix+"_scores","subset metric mode seed n value",scores)
    save(prefix+"_pairs","subset metric mode ref delta lo hi negative_drives",details)
    save(prefix+"_aux","mode seed accuracy macro_f1 start_recall stop_recall",aux)


if __name__=="__main__":
    if "--partial" in sys.argv:
        main(SEEDS,ALL[:7])
        main((17,37),ALL,"history5_matched")
    else:
        main()
