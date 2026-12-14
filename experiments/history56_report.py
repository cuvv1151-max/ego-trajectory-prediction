"""Aggregate by clip and seed. Future observations only define outcomes."""
import numpy as np
from experiments.history56 import DIR, MODES, SEEDS, digest, METRICS, inputs
from experiments.history55 import groups
from experiments.bottleneck import paired, save


def diagnose(z, starts):
    a = z["active"]
    hit = z["reaches_2m"].astype(bool)
    early = a[:, :6].any(1) & starts
    i = np.flatnonzero(early)
    j = a[i].argmax(1)
    tick = 5*j
    tr, cmd, goal = z["trace"], z["cmd"], z["goal"]
    plan = z["plans"][i, j]
    t = tick[:, None] + np.arange(5)
    req, actual = cmd[i[:, None], t], tr[i[:, None], t+1, 5]
    v = tr[i, tick, 3]
    peak = np.linalg.norm(tr[i, :, :2]-tr[i, :1, :2], axis=-1).max(1)
    metrics = dict(trigger_s=j*.5, speed=v, x05=plan[:, 0, 0], x1=plan[:, 1, 0],
                   x15=plan[:, 2, 0], x3=plan[:, 5, 0], goal=goal[i, tick],
                   command=req[:, 0], executed=actual[:, 0],
                   positive=req[:, 0] > 0, nonforward=plan[:, 1, 0] <= 0,
                   limited_first=req[:, 0] > actual[:, 0]+1e-6,
                   limited_any=(req > actual+1e-6).any(1),
                   dv05=tr[i, tick+5, 3]-v, dv1=tr[i, tick+10, 3]-v,
                   next_off=~a[i, j+1], switches=(a[i, 1:] != a[i, :-1]).sum(1),
                   active_count=a[i].sum(1), peak=peak,
                   max_goal=goal[i].max(1), max_goal_active=np.where(a[i], goal[i, ::5], 0).max(1))
    return hit[i], metrics


def main():
    _, d = inputs()
    g = groups(d)
    # Initial speed bins for descriptive analysis only.
    vel = np.linalg.norm(d["poses"][:, 4, :2]-d["poses"][:, 3, :2], axis=1)/(-d["times"][:, 3])
    yaw = d["poses"][:, 4, 2]
    forward = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
    logged = np.einsum("ntd,nd->nt", d["poses"][:, 4:, :2]-d["poses"][:, 4:5, :2], forward)
    bins = {"near_rest": vel < .1, "slow_roll": vel >= .1}
    values, details, strata = {}, [], []
    for seed in SEEDS:
        for mode in MODES:
            with np.load(DIR/f"h56_{mode}_{seed}.npz") as z:
                assert (z["split"].item(), z["seed"].item(), z["mode"].item()) == (digest(), seed, mode)
                np.testing.assert_array_equal(z["T"], d["T"])
                for k in METRICS:
                    v = z[k].astype(float)
                    assert v.shape == (len(d["T"]),) and np.isfinite(v).all()
                    values.setdefault((mode, k), []).append(v)
                if mode == "base":
                    hit, m = diagnose(z, g["start"])
                    details.append((hit, m))
                for name, mask in bins.items():
                    idx = g["start"] & mask
                    initial = z["active"][idx, 0]
                    early = z["active"][idx, :6].any(1)
                    success = z["reaches_2m"][idx].astype(bool)
                    pred = z["plans"][idx, 0, :, 0] if mode == "base" else None
                    strata.append([seed, mode, name, idx.sum(), initial.sum(), early.sum(),
                                   success.sum(), (early & success).sum(), (logged[idx].max(1)>=2).sum(),
                                   logged[idx, 10].mean(), logged[idx, 30].mean(),
                                   pred[:, 1].mean() if pred is not None else "",
                                   pred[:, 5].mean() if pred is not None else ""])
    save("history56_speed", "seed mode bin n initial early success early_hit logged_forward_2m x1_logged x3_logged x1_base x3_base", strata)
    diagnostic = []
    for seed, (hit, m) in zip((*SEEDS, "pooled"), details+[
            (np.concatenate([h for h,_ in details]),
             {k:np.concatenate([v[k] for _,v in details]) for k in details[0][1]})]):
        for group, mask in (("early_hit", hit), ("early_miss", ~hit)):
            for k, v in m.items():
                x = v[mask].astype(float)
                if len(x):
                    diagnostic.append([seed, group, k, len(x), x.mean(), *np.quantile(x,[.25,.5,.75])])
    rows, pairs = [], []
    for group, use in g.items():
        for k in METRICS:
            if k == "reaches_2m" and group not in ("start","hold","creep"):
                continue
            for mode in MODES:
                v = np.stack(values[mode,k])[:,use]
                avg = v.mean(0)
                for seed, row in zip((*SEEDS, "mean"), [*v, avg]):
                    rows.append([group,k,mode,seed,len(row),row.mean()])
                if mode == "base":
                    base = avg
                else:
                    pairs.append([group,k,mode,"base",*paired(avg-base,d["parent"][use]),
                                  int(((v==1)&(np.stack(values["base",k])[:,use]==0)).sum()) if k=="reaches_2m" else "",
                                  int(((v==0)&(np.stack(values["base",k])[:,use]==1)).sum()) if k=="reaches_2m" else ""])
    save("history56_diagnostics","seed group metric n mean q25 median q75",diagnostic)
    save("history56_scores","subset metric mode seed n value",rows)
    save("history56_pairs","subset metric mode ref delta lo hi negative_drives new_cross lost_cross",pairs)


if __name__ == "__main__":
    main()
