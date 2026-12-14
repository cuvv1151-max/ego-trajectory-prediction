"""Score initial plans and paired six-second rollouts on Boston development."""
import numpy as np
import torch
from experiments.history57 import (MODES, DIR, SEEDS, METRICS, digest, inputs, groups,
                                   logged_xy, onset)
from experiments.bottleneck import paired, save


def main(seeds=SEEDS, modes=MODES, prefix_out="history57"):
    _, d = inputs()
    g = groups(d)
    v = np.linalg.norm(d["poses"][:,4,:2]-d["poses"][:,3,:2], axis=1)/(-d["times"][:,3])
    truth = logged_xy(d["times"], d["poses"], 4)
    timing = onset(torch.tensor(truth[:,:,0])).numpy()
    g["near"] = g["start"] & (v < .1)
    g["rolling"] = g["start"] & (v >= .1)
    g["prompt"] = g["start"] & (timing < 6)
    g["delayed"] = g["start"] & (timing == 6)
    values, aux = {}, []
    for seed in seeds:
        for mode in modes:
            prefix = "h56" if mode == "base" else "h57"
            with np.load(DIR/f"{prefix}_{mode}_{seed}.npz") as z:
                assert (z["split"].item(), z["seed"].item(), z["mode"].item()) == (digest(), seed, mode)
                np.testing.assert_array_equal(z["T"], d["T"])
                plan = z["plans"][:,0] if mode == "base" else z["first"]
                a = z["active"]
                if mode == "base":
                    for key in ("start","near","hold"):
                        g[key+"_initial"] = g[key] & a[:,0]
                    if seed == seeds[0]:
                        initial = a[:,0]
                    np.testing.assert_array_equal(a[:,0], initial)
                else:
                    np.testing.assert_array_equal(a[:,0], initial)
                metrics = {k:z[k] for k in METRICS}
                metrics.update(ade=np.linalg.norm(plan-truth,axis=2).mean(1),
                               x1=plan[:,1,0], x3=plan[:,5,0], ever=a.any(1))
                for k, v0 in metrics.items():
                    assert v0.shape == (len(truth),) and np.isfinite(v0).all()
                    values.setdefault((mode,k), []).append(v0.astype(float))
                if mode == "expert":
                    low = ~g["moving"]
                    p = z["prob"][low]
                    y = g["start"][low]
                    diff = p[y,None]-p[~y]
                    aux.append([seed, low.sum(), y.sum(), (diff>0).mean()+.5*(diff==0).mean(),
                                ((p-y)**2).mean(), ((z["timing"] == timing)[g["start"]]).mean(),
                                abs(z["conditional"]-truth[:,:,0])[g["start"]].mean()])
    rows, pairs = [], []
    for name, mask in g.items():
        if not mask.any():
            continue
        for k in metrics:
            if k == "reaches_2m" and name in ("all","moving"):
                continue
            for mode in modes:
                a = np.stack(values[mode,k])[:,mask]
                avg = a.mean(0)
                for s, x in zip((*seeds,"mean"), [*a, avg]):
                    rows.append([name,k,mode,s,len(x),x.mean()])
                refs = [] if mode == "base" else ["base"]
                if mode in ("expert","weighted"):
                    refs.append("mean")
                if mode == "weighted" and prefix_out == "history57":
                    refs.append("expert")
                for ref in refs:
                    b = np.stack(values[ref,k])[:,mask]
                    delta = paired(avg-b.mean(0), d["parent"][mask])
                    events = [(a>b).sum(),(a<b).sum()] if k=="reaches_2m" else ["",""]
                    pairs.append([name,k,mode,ref,*delta,*events])
    save(prefix_out + "_scores","subset metric mode seed n value", rows)
    save(prefix_out + "_pairs","subset metric mode ref delta lo hi negative_drives new_cross lost_cross", pairs)
    save(prefix_out + "_aux","seed low starts auc brier timing_accuracy conditional_x_mae", aux)


if __name__ == "__main__":
    import sys
    if "--partial" in sys.argv:
        main(SEEDS, MODES[:3], "history57_core")
        main((17,73), MODES, "history57_matched")
    else:
        main()
