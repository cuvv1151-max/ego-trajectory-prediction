"""Average precision with tied scores, paired drive intervals for replay."""
import numpy as np
from experiments.intent_balance import METHODS, DIR, SEEDS, TRAIN, digest, read, load, data, METRICS
from experiments.longitudinal_report import confusion, rates
from experiments.bottleneck import labels, paired, save


def ap(y,p):
    order = np.argsort(-p)
    ends = np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    tp = y[order].cumsum()[ends]
    return (np.diff(np.r_[0,tp])*tp/(ends+1)).sum()/y.sum()


def main():
    c,d = read(["dev"]),load("dev")
    groups = labels(d,c)
    classes,cal,rows,pairs = [],[],[],[]
    runs = {}
    for s in SEEDS:
        with np.load(DIR/f"ib_{s}.npz") as z:
            assert z["split"].item()==digest()
            np.testing.assert_array_equal(z["T"],d["T"])
            cal.append([s,*z["cal"]])
            y = z["y"]
            low = y<2
            for m in ("student",*METHODS):
                if m!="student":
                    q = z[m+"/q"]
                    np.testing.assert_allclose(q.sum(1),1,atol=1e-6)
                    pred = q.argmax(1)
                    cm = confusion(y,pred)
                    r = rates(cm)
                    classes.append([m,s,(pred==y).mean(),r[:,2].mean(),*r[1],
                                    ap(y[low]==1,q[low,1]),cm[1,1],cm[0,1],cm[0,1]/cm[0].sum()])
                for k in ("ade",*METRICS):
                    runs.setdefault((m,k),[]).append(z[m+"/"+k])
    for m in METHODS:
        vals = np.array([a[2:] for a in classes if a[0]==m],float)
        classes.append([m,"mean",*vals.mean(0)])
    for name in ("all","start","hold","slowing","stop","turn","multi"):
        mask = groups[name]
        for k in ("ade",*METRICS):
            if k=="reaches_2m" and name not in ("start","hold"):
                continue
            avg = {}
            for m in ("student",*METHODS):
                v = np.asarray(runs[m,k],float)[:,mask]
                assert np.isfinite(v).all()
                avg[m] = v.mean(0)
                for s,val in zip((*SEEDS,"mean"),[*v,avg[m]]):
                    rows.append([name,k,m,s,len(val),val.mean()])
                for ref in ("student","ce","hierarchy"):
                    if ref in avg and ref!=m:
                        pairs.append([name,k,m,ref,*paired(avg[m]-avg[ref],d["parent"][mask])])
    save("balance_classes","mode seed accuracy macro_f1 precision recall f1 low_ap tp fp hold_fpr",classes)
    save("balance_calibration","seed threshold starts holds recall hold_fpr",cal)
    save("balance_scores","subset metric mode seed n value",rows)
    save("balance_pairs","subset metric mode ref delta lo hi negative_drives",pairs)
    for parts in (TRAIN[:3],TRAIN[3:],["dev"]):
        print(parts,np.bincount(data(parts)[2].numpy()))


if __name__=="__main__":
    main()
