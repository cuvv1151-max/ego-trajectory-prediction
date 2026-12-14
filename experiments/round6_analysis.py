"""Exploratory analysis of the round 6 test outputs (docs/round6_analysis.md).

    python -m experiments.round6_analysis [ARTIFACTS]

ARTIFACTS defaults to artifacts/joint. Reads the frozen round 6a and 6b outputs and their
caches; changes nothing and fits nothing. Every printed number in the analysis comes from here.
"""
import sys
from pathlib import Path

import numpy as np

from experiments.history57 import logged_xy
from src.features.observations import observations
from src.features.start import FEATURES, initial_features
from src.models.start_gate import design, scores

SEEDS = (17, 37, 73)


def cohorts(d):
    xy, t = d["poses"][:, :, :2], d["times"]
    speed = np.hypot(*(xy[:, 4]-xy[:, 3]).T)/(-t[:, 3])
    peak = np.hypot(*(xy[:, 4:]-xy[:, 4:5]).transpose(2, 0, 1)).max(1)
    low = speed < .5
    return dict(speed=speed, moving=~low, near=low & (peak >= 2) & (speed < .1),
                hold=low & (peak <= .5))


def load(root, city):
    """Cache fields, lead flag and vehicle count at t=0, and per-seed outputs."""
    if city == "Boston test":
        caches = [root/"multicity"/p/"replay.npz" for p in ("test0", "test1")]
        files = lambda s, m: [root/"multicity"/"neighbors"/f"r6_{p}_{m}_{s}.npz" for p in ("test0", "test1")]
        student = lambda s: [(root/"multicity"/f"eval_{p}_{s}.npz", "student/") for p in ("test0", "test1")]
    else:
        caches = [root/"singapore"/"test"/"replay.npz"]
        files = lambda s, m: [root/"singapore"/f"eval_{m}_{s}.npz"]
        student = lambda s: [(root/"singapore"/f"eval_student_{s}.npz", "")]
    fields, x, lead, count = [], [], [], []
    for path in caches:
        z = dict(np.load(path))
        raw, _ = observations(z["poses"][:, :5], z["times"][:, :5], z["boxes"], z["offsets"], range(5))
        x.append(initial_features(z))
        lead.append(raw[:, 12] > 0)
        n = len(z["T"])
        c = np.zeros(n)
        for i in range(n):
            b = z["boxes"][z["offsets"][i*65+4]:z["offsets"][i*65+5]]
            c[i] = (np.hypot(b[:, 1]-z["poses"][i, 4, 0], b[:, 2]-z["poses"][i, 4, 1]) <= 40).sum() if len(b) else 0
        count.append(c)
        fields.append({k: z[k] for k in ("poses", "times", "parent")})
    d = {k: np.concatenate([f[k] for f in fields]) for k in fields[0]}
    d.update(x=np.vstack(x), lead=np.concatenate(lead), vehicles=np.concatenate(count))
    runs = {}
    for s in SEEDS:
        for m in ("hard", "switch"):
            parts = [dict(np.load(f)) for f in files(s, m)]
            runs[m, s] = {k: np.concatenate([p[k] for p in parts]) for k in ("mean_error", "off_map", "first", "active", "reaches_2m")}
        runs["student", s] = {k: np.concatenate([np.load(f)[prefix+k] for f, prefix in student(s)]) for k in ("reaches_2m", "off_map")}
    return d, runs


def seed_bias(d, runs, g):
    truth = logged_xy(d["times"], d["poses"], 4)
    m = g["moving"]
    for s in SEEDS:
        e = runs["hard", s]["mean_error"]
        plan = runs["hard", s]["first"]
        lon = plan[m, 5, 0]-truth[m, 5, 0]
        print(f"    seed {s}: replay mean {e.mean():.3f} m (moving {e[m].mean():.3f}) | 3 s ADE moving "
              f"{np.linalg.norm(plan[m]-truth[m], axis=2).mean():.3f} | longitudinal bias {lon.mean():+.3f} m | "
              f"planned/logged distance {plan[m, 5, 0].sum()/truth[m, 5, 0].sum():.3f} | lateral bias "
              f"{(plan[m, 5, 1]-truth[m, 5, 1]).mean():+.3f} m | off-map {100*runs['hard', s]['off_map'].mean():.2f}%")
    diff = runs["hard", 17]["mean_error"]-(runs["hard", 37]["mean_error"]+runs["hard", 73]["mean_error"])/2
    dm, par = diff[m], d["parent"][m]
    top = np.sort(dm)[::-1]
    worse = sum(dm[par == p].mean() > 0 for p in np.unique(par))
    print(f"    seed 17 minus mean of 37 and 73, moving clips: mean {dm.mean():+.3f} m, median {np.median(dm):+.3f} m, "
          f"worse on {100*(dm > 0).mean():.1f}% of clips and {worse} of {len(np.unique(par))} drives, "
          f"top 5% of clips carry {top[:len(top)//20].sum()/dm.sum():.0%} of the excess")
    sp = g["speed"][m]
    print("    by initial speed: " + ", ".join(f"{lo}-{hi} m/s {dm[(sp >= lo) & (sp < hi)].mean():+.3f} m"
                                            for lo, hi in ((.5, 3), (3, 8), (8, 40))))


def near_rest(d, runs, g, gate):
    near = g["near"]
    s0 = scores(d["x"], gate, "lead")
    cut = gate["leadcut"][0]
    print(f"    near-rest starts {near.sum()}, with a lead vehicle at t=0 {100*d['lead'][near].mean():.0f}%, "
          f"gate open at t=0 {100*((d['x'][near, 0] < .5) & (s0[near] > cut)).mean():.1f}%")
    for label, m in (("with lead", near & d["lead"]), ("no lead", near & ~d["lead"])):
        a = np.stack([runs["switch", s]["active"][m] for s in SEEDS]).any(2)
        r = np.stack([runs["switch", s]["reaches_2m"][m] for s in SEEDS])
        rs = np.stack([runs["student", s]["reaches_2m"][m] for s in SEEDS])
        print(f"    {label:9s} {m.sum():3d} clips | gate ever open {100*a.mean():5.1f}% | switch crossing "
              f"{100*r.mean():5.1f}% | student crossing {100*rs.mean():5.1f}%")
    for name in ("moving", "near", "hold"):
        m = g[name]
        print(f"    {name:6s} lead {100*d['lead'][m].mean():3.0f}%, vehicles within 40 m {d['vehicles'][m].mean():4.1f}")
    return (design(d["x"], gate["leadmu"], gate["leadsd"])[:, 1:]*gate["leadb"][1:])[near]


def development():
    """Round 5.0 fusion model on the 30 Boston development drives, from the tracked results."""
    import csv
    path = Path(__file__).resolve().parents[1]/"results"/"history5_scores.csv"
    rows = {(r["metric"], r["seed"]): float(r["value"]) for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["subset"] == "all" and r["mode"] == "fusion"}
    print("Development, round 5.0 fusion model (all 1,683 clips)")
    for s in SEEDS:
        print(f"    seed {s}: open-loop ADE {rows['ade', str(s)]:.3f} m | replay mean {rows['mean_error', str(s)]:.3f} m"
              f" | replay endpoint {rows['final_error', str(s)]:.3f} m")


def main(root):
    development()
    gate = dict(np.load(root/"multicity"/"neighbors"/"h55_gate.npz"))
    contributions = {}
    for city in ("Boston test", "Singapore"):
        d, runs = load(root, city)
        g = cohorts(d)
        print(f"\n{city}: {len(d['parent'])} clips, {len(set(d['parent']))} drives")
        print("  Seed dependence of the round 5 base model (hard negatives)")
        seed_bias(d, runs, g)
        print("  Near-rest starts")
        contributions[city] = near_rest(d, runs, g, gate)
    print("\nGate logit contribution on near-rest starts, Singapore minus Boston test")
    delta = contributions["Singapore"].mean(0)-contributions["Boston test"].mean(0)
    for j in np.argsort(delta)[:4]:
        print(f"    {FEATURES[j]:13s} {delta[j]:+.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/joint"))
