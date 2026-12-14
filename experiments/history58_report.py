"""Dev-only paired policy metrics and first-decision reliability."""
import numpy as np
from experiments.history58 import MODES, DIR, SEEDS, METRICS, digest, inputs
from experiments.history57 import groups, logged_xy
from experiments.bottleneck import paired, save


def reliability(p, y):
    p = np.clip(p.astype(float),1e-8,1-1e-8)
    gap = p-y
    idx = (10*p).astype(int)
    ece = np.abs(np.bincount(idx,weights=gap)).sum()/len(p)
    diff = p[y,None]-p[~y]
    return [(gap**2).mean(), -np.where(y,np.log(p),np.log1p(-p)).mean(),
            ece, (diff>0).mean()+.5*(diff==0).mean()]


def matched_reference(runs, groups):
    """Descriptive interpolation only, no policy selection or additional replay."""
    def rate(mode, subset):
        return np.stack(runs[mode,"reaches_2m"])[:,groups[subset]].mean()
    lo, hi = rate("confirm","hold"), rate("weighted","hold")
    budget = rate("hard","hold")
    if not lo < budget < hi:
        raise ValueError("No matching bracket")
    w = (budget-lo)/(hi-lo)
    rows = []
    for subset in ("hold","start","near","rolling"):
        ref = (1-w)*rate("confirm",subset) + w*rate("weighted",subset)
        rows.append([subset, w, ref, rate("hard",subset), rate("hard",subset)-ref])
    return rows


def main():
    _, d = inputs()
    truth = logged_xy(d["times"],d["poses"],4)
    g = groups(d)
    v = np.linalg.norm(d["poses"][:,4,:2]-d["poses"][:,3,:2],axis=1)/(-d["times"][:,3])
    g["near"] = g["start"] & (v < .1)
    g["rolling"] = g["start"] & (v >= .1)
    low = ~g["moving"]
    runs, quality = {}, []
    for seed in SEEDS:
        for mode in MODES:
            base = mode=="weighted"
            prefix = "h57" if base else "h58_eval"
            with np.load(DIR/f"{prefix}_{mode}_{seed}.npz") as a:
                assert (a["seed"].item(), a["mode"].item(), a["split"].item())==(seed, mode, digest())
                np.testing.assert_array_equal(a["T"], d["T"])
                use = a["active"] if base else a["used"]
                if base:
                    original = use
                else:
                    assert not (use.any(1) & ~original.any(1)).any()
                if mode in ("weighted","cal","hard"):
                    quality.append([mode,seed,low.sum(),*reliability(a["prob"][low],g["start"][low])])
                metrics = {k:a[k].astype(float) for k in METRICS}
                metrics.update(ade=np.linalg.norm(a["first"]-truth,axis=2).mean(1),
                               ever=use.any(1).astype(float),initial=use[:,0].astype(float))
                for k, v0 in metrics.items():
                    assert v0.shape==(len(truth),) and np.isfinite(v0).all()
                    runs.setdefault((mode,k),[]).append(v0)
    rows, contrasts = [], []
    for name, mask in g.items():
        for k in metrics:
            if k=="reaches_2m" and name in ("moving","all"):
                continue
            for mode in MODES:
                a = np.stack(runs[mode,k])[:,mask]
                for s, x in zip((*SEEDS, "mean"),[*a,a.mean(0)]):
                    rows.append([name,k,mode,s,len(x),x.mean()])
                refs = [] if mode=="weighted" else ["weighted"]
                if mode in ("fixed","dynamic","confirm"):
                    refs.append("cal")
                if mode=="dynamic":
                    refs.append("fixed")
                for ref in refs:
                    b = np.stack(runs[ref,k])[:,mask]
                    delta = paired((a-b).mean(0),d["parent"][mask])
                    changes = [(a>b).sum(),(a<b).sum()] if k=="reaches_2m" else ["",""]
                    contrasts.append([name,k,mode,ref,*delta,*changes])
    for m in ("weighted","cal","hard"):
        quality.append([m,"mean",low.sum(),*np.mean([r[3:] for r in quality if r[0]==m],0)])
    save("history58_budget","subset weighted_share reference_expected hard_observed delta",matched_reference(runs,g))
    save("history58_scores","subset metric mode seed n value",rows)
    save("history58_pairs","subset metric mode ref delta lo hi negative_drives new_cross lost_cross",contrasts)
    save("history58_quality","mode seed n brier logloss ece10 auc",quality)


if __name__ == "__main__":
    main()
