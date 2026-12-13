"""Six-class development diagnostics and paired replay comparisons."""
import numpy as np
import argparse
from experiments.longitudinal import (MODES, CLASSES, data, read, load, batch, blend,
    classify, SEEDS, digest, DIR, METRICS)
from experiments.bottleneck import labels, paired, save


def confusion(y,pred):
    return np.bincount(6*y+pred,minlength=36).reshape(6,6)


def rates(cm):
    tp = cm.diagonal()
    precision = tp/cm.sum(0).clip(min=1)
    recall = tp/cm.sum(1).clip(min=1)
    f1 = 2*tp/(cm.sum(0)+cm.sum(1)).clip(min=1)
    return np.stack([precision,recall,f1],1)


def main(seeds):
    if not seeds or len(set(seeds))!=len(seeds) or not set(seeds)<=set(SEEDS):
        raise ValueError(seeds)
    d,c = load("dev"),read(["dev"])
    _,v,y = data(["dev"])
    y = y.numpy()
    g = labels(d,c)
    runs,classes,matrices = {},[],[]
    for s in seeds:
        with np.load(DIR/f"long_eval_{s}.npz") as z:
            assert z["split"].item()==digest()
            np.testing.assert_array_equal(z["T"],d["T"])
            np.testing.assert_array_equal(z["y"],y)
            p,l,_,_ = batch(c,s)
            baseline = classify(v,blend(p,l.softmax(1))).numpy()
            for m in MODES:
                cm = confusion(y,baseline if m=="student" else z[m+"/pred"])
                matrices.append((m,s,cm))
                for k in ("ade",*METRICS):
                    r = z[m+"/"+k]
                    assert np.isfinite(r).all()
                    runs.setdefault((m,k),[]).append(r)
    cells = []
    for m in MODES:
        cms = np.stack([a for mode,s,a in matrices if mode==m])
        metrics = np.stack([rates(a) for a in cms])
        for s,cm,r in zip((*seeds,"mean"),[*cms,cms.mean(0)],[*metrics,metrics.mean(0)]):
            classes.append([m,s,"macro",len(y),cm.trace()/len(y),*r.mean(0)])
            for i,name in enumerate(CLASSES):
                classes.append([m,s,name,int((y==i).sum()),"",*r[i]])
                cells.append([m,s,name,*cm[i]])
    rows,contrasts = [],[]
    for name in ("all","start","hold","stop","slowing","multi","turn","slow_multi"):
        mask = g[name]
        for k in ("ade",*METRICS):
            if k=="reaches_2m" and name not in ("start","hold"):
                continue
            avg = {}
            for m in MODES:
                vals = np.array(runs[m,k],dtype=float)[:,mask]
                assert np.isfinite(vals).all()
                avg[m] = vals.mean(0)
                for s,a in zip((*seeds,"mean"),[*vals,avg[m]]):
                    rows.append([name,k,m,s,len(a),a.mean()])
                for ref in MODES[:MODES.index(m)]:
                    contrasts.append([name,k,m,ref,*paired(avg[m]-avg[ref],d["parent"][mask])])
    save("longitudinal_classes","mode seed class n accuracy precision recall f1",classes)
    save("longitudinal_confusion","mode seed truth "+" ".join(CLASSES),cells)
    save("longitudinal_scores","subset metric mode seed n value",rows)
    save("longitudinal_pairs","subset metric mode ref delta lo hi lower_drives",contrasts)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    main(parser.parse_args().seeds)
