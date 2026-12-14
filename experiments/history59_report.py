"""Drive-paired outcomes and plan revisions at aligned future times."""
import numpy as np
from experiments.history59 import DIR, SEEDS, METRICS, MODES, inputs, digest
from experiments.history57 import groups, logged_xy
from experiments.bottleneck import paired, save


def routing(z, mask):
    active = z["active"][z["ever"]]
    use = mask[z["ever"]]
    w = z["weight"][use]
    active = active[use]
    rev = z["revision"][use]
    if not len(w):
        return None
    first = w[np.arange(len(w)), active.argmax(1)]
    changes = (np.diff(w >= .5,axis=1) & active[:,1:] & active[:,:-1]).sum(1)
    return [len(w), first.mean(), w[active].mean(), changes.mean(), rev.mean(),
            np.quantile(rev,.95), rev.max(1).mean()]


def load_run(mode, seed, override=None):
    """Saved replay for one mode and seed, unless override supplies a substitute."""
    if override and (mode, seed) in override:
        return override[mode, seed]
    with np.load(DIR/f"h59_{mode}_{seed}.npz") as z:
        return dict(z)


def main(override=None, prefix="history59"):
    """override maps (mode, seed) to arrays shaped like a saved replay (used by the audit)."""
    _, d = inputs()
    g = groups(d)
    speed = np.linalg.norm(d["poses"][:,4,:2]-d["poses"][:,3,:2],axis=1)/(-d["times"][:,3])
    g["near"] = g["start"] & (speed < .1)
    g["rolling"] = g["start"] & (speed >= .1)
    truth = logged_xy(d["times"],d["poses"],4)
    runs, routes = {}, []
    for seed in SEEDS:
        for mode in MODES:
            z = load_run(mode, seed, override)
            assert (z["seed"].item(),z["mode"].item(),z["split"].item())==(seed,mode,digest())
            np.testing.assert_array_equal(z["T"],d["T"])
            if mode=="hard":
                ref = z["ever"]
            np.testing.assert_array_equal(z["active"].any(1),ref)
            np.testing.assert_array_equal(z["ever"],ref)
            assert z["revision"].shape==(ref.sum(),11)
            metrics = {k:z[k].astype(float) for k in METRICS}
            metrics["ade"] = np.linalg.norm(z["first"]-truth,axis=2).mean(1)
            for k, v in metrics.items():
                assert v.shape==(len(truth),) and np.isfinite(v).all()
                runs.setdefault((mode,k),[]).append(v)
            for name, mask in g.items():
                r = routing(z,mask)
                if r is not None:
                    routes.append([name,mode,seed,*r])
    rows, pairs = [], []
    for name, mask in g.items():
        for mode in MODES:
            rr = [r[3:] for r in routes if r[:2]==[name,mode]]
            if rr:
                routes.append([name,mode,"mean",*np.mean(rr,axis=0)])
        for k in metrics:
            if k=="reaches_2m" and name in ("moving","all"):
                continue
            for idx, mode in enumerate(MODES):
                v = np.stack(runs[mode,k])[:,mask]
                for seed, x in zip((*SEEDS,"mean"),[*v,v.mean(0)]):
                    rows.append([name,k,mode,seed,len(x),x.mean()])
                for ref in MODES[:idx]:
                    b = np.stack(runs[ref,k])[:,mask]
                    delta = paired((v-b).mean(0), d["parent"][mask])
                    events = [(v>b).sum(),(v<b).sum()] if k=="reaches_2m" else ["",""]
                    pairs.append([name,k,mode,ref,*delta,*events])
    save(f"{prefix}_scores","subset metric mode seed n value",rows)
    save(f"{prefix}_pairs","subset metric mode ref delta lo hi negative_drives new_cross lost_cross",pairs)
    save(f"{prefix}_routing","subset mode seed clips first_weight active_weight flips revision p95 mean_max",routes)


if __name__=="__main__":
    main()
