"""Audit a failed full-replay check: which fields moved, for which clips, and
whether any reported number changes. Run after `history59 ... --verify`
has written h59_full_{mode}_{seed}.npz.

    python -m experiments.history59_audit "$BOS" 37 smooth

Decision rule, fixed before the audit is run:
  accept  no event flips and no published value moves by 5e-6 or more
          -> keep the published tables, record the deviation, keep the tolerance
  update  no event flips but some published values change
          -> report the changed values; do not silently widen the tolerance
  events  overlap, off_map, reaches_2m or gate activation differs for a clip
          -> the reuse shortcut changed an outcome; rerun the mode without reuse
  nondet  the repeat run with the original clip set differs from the saved run
          -> run-to-run nondeterminism; fix thread or library settings first
"""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.history59 import (DIR, SEEDS, METRICS, MODES, Mix, Expert, digest, inputs,
                                   restore, subset)
from experiments.history59_fit import Router
from experiments.history57 import groups, observations
from experiments.evaluate_multimodal import save
from experiments.train_joint import OUT
from experiments import history59_report

RESULTS = Path(__file__).resolve().parents[1]/"results"
DISCRETE = ("active", "overlap", "off_map", "reaches_2m")
FIELDS = (*METRICS, "first", "active", "revision", "weight")
EVER_ONLY = ("revision", "weight")      # stored for ever-active clips only
TABLES = {"scores": ("subset", "metric", "mode", "seed"),
          "pairs": ("subset", "metric", "mode", "ref"),
          "routing": ("subset", "mode", "seed")}


def per_clip(a, b):
    """Largest absolute difference per clip over any trailing axes."""
    d = np.abs(np.asarray(a, float)-np.asarray(b, float))
    return d.reshape(len(d), -1).max(1) if d.ndim > 1 else d


def compare(saved, other, ever):
    """One row per field: how many clips differ, by how much, and which."""
    ids = np.flatnonzero(ever)
    rows = []
    for k in FIELDS:
        a, b = np.asarray(saved[k]), np.asarray(other[k])
        if a.shape != b.shape:
            raise ValueError(f"{k}: {a.shape} vs {b.shape}")
        if not (np.isfinite(a.astype(float)).all() and np.isfinite(b.astype(float)).all()):
            raise ValueError(f"{k}: non-finite values")
        diff = per_clip(a, b)
        hit = np.flatnonzero(diff)
        clips = ids[hit] if k in EVER_ONLY else hit
        rows.append(dict(field=k, kind="event" if k in DISCRETE else "continuous",
                         differing=len(clips), max_abs=float(diff.max()) if len(diff) else 0.,
                         clips=[int(i) for i in clips]))
    return rows


def describe(i, d, g, saved, other, ever):
    """Context for one clip: cohort, speed, first activation and routing weights."""
    speed = np.linalg.norm(d["poses"][i,4,:2]-d["poses"][i,3,:2])/(-d["times"][i,3])
    cohort = [k for k in ("start", "hold", "creep", "moving") if g[k][i]]
    if g["start"][i]:
        cohort.append("near" if speed < .1 else "rolling")
    out = dict(clip=int(i), T=str(d["T"][i]), drive=str(d["parent"][i]), cohort="/".join(cohort),
               initial_speed=float(speed), ever=bool(ever[i]))
    rows = {k: slice(i, i+1) for k in FIELDS if k not in EVER_ONLY}
    if ever[i]:
        pos = int(np.searchsorted(np.flatnonzero(ever), i))
        rows.update({k: slice(pos, pos+1) for k in EVER_ONLY})
        active = np.asarray(saved["active"][i], bool)
        w = np.asarray(saved["weight"][pos])[active]
        out.update(first_active=int(active.argmax()), active_steps=int(active.sum()),
                   weights=np.round(w, 4).tolist(), in_ramp=bool(((w > 0) & (w < 1)).any()))
    out["diffs_native"] = {k: float(per_clip(saved[k][s], other[k][s])[0])
                       for k, s in rows.items()}
    return out


def read_table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_number(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def table_changes(base, new, keys, tol=5e-6):
    """Cells that differ: integers and text exactly, floats by at least half a unit in the
    fifth decimal (0.01 mm or 0.001 percentage points), so rounding-boundary flips are ignored."""
    index = {tuple(r[k] for k in keys): r for r in new}
    if len(index) != len(new) or len(base) != len(new):
        raise ValueError("tables do not align")
    changes = []
    for r in base:
        key = tuple(r[k] for k in keys)
        other = index[key]
        for col, value in r.items():
            if col in keys:
                continue
            a, b = as_number(value), as_number(other[col])
            if isinstance(a, float) or isinstance(b, float):
                same = abs(float(a)-float(b)) < tol
            else:
                same = a == b
            if not same:
                changes.append((key, col, value, other[col]))
    return changes


def verdict(field_rows, changes, repeat_rows=None):
    if repeat_rows is not None and any(r["differing"] for r in repeat_rows):
        return "nondet"
    if any(r["differing"] for r in field_rows if r["kind"] == "event"):
        return "events"
    return "update" if changes else "accept"


def load(mode, seed, tag):
    name = f"h59_{mode}_{seed}.npz" if tag is None else f"h59_{tag}_{mode}_{seed}.npz"
    with np.load(DIR/name) as z:
        assert (z["seed"].item(), z["mode"].item(), z["split"].item()) == (seed, mode, digest())
        return dict(z)


def probe(path, seed, mode, ever):
    """First replanning step on the full clip set and on the saved subset."""
    gate, full = inputs()
    p = Mix(gate, seed, path, "lead")
    p.hard = restore(Expert(), "h58_hard", seed)
    p.weighted = restore(Expert(), "h57", seed)
    p.router = restore(Router(), "h59_router", seed)
    p.variant = mode
    plans, weights = {}, {}
    for name, take in (("full", np.ones_like(ever)), ("subset", ever)):
        d = subset(full, take)
        raw, actors = observations(d["poses"][:,:5], d["times"][:,:5], d["boxes"], d["offsets"], range(5))
        p.active, p.world, p.weights = [], [], []
        plan = p.plan("greedy", d["poses"][:,4,:3], raw, actors)
        keep = ever[take]
        plans[name], weights[name] = plan[keep], p.weights[0][keep]
    return (float(np.abs(plans["full"]-plans["subset"]).max()),
            float(np.abs(weights["full"]-weights["subset"]).max()))


def main(path, seed, mode):
    assert seed in SEEDS and mode in MODES
    saved, fullrun = load(mode, seed, None), load(mode, seed, "full")
    np.testing.assert_array_equal(saved["T"], fullrun["T"])
    ever = saved["ever"]
    _, d = inputs()
    np.testing.assert_array_equal(saved["T"], d["T"])
    g = groups(d)

    rows = compare(saved, fullrun, ever)
    print(f"\nSaved run vs full replay, seed {seed}, {mode} ({ever.sum()} active clips of {len(ever)})")
    for r in rows:
        print(f"  {r['field']:12s} {r['kind']:10s} differing={r['differing']:4d} "
              f"max_abs={r['max_abs']:.9g}")
    save(f"history59_audit_{mode}_{seed}_fields", "field kind differing max_abs clips",
         [[r["field"], r["kind"], r["differing"], r["max_abs"], " ".join(map(str, r["clips"]))]
          for r in rows])

    for i in sorted({c for r in rows for c in r["clips"]}):
        print("  clip", describe(i, d, g, saved, fullrun, ever))

    repeat_rows = None
    if (DIR/f"h59_repeat_{mode}_{seed}.npz").exists():
        repeat_rows = compare(saved, load(mode, seed, "repeat"), ever)
        moved = [r["field"] for r in repeat_rows if r["differing"]]
        print("\nRepeat with the saved clip set:", "identical" if not moved else f"differs in {moved}")
    else:
        print("\nNo repeat run. For a determinism check run:\n"
              f"  python -m experiments.history59 \"$BOS\" {seed} --only={mode} --tag=repeat")

    torch.set_num_threads(2)
    plan_gap, weight_gap = probe(path, seed, mode, ever)
    print(f"\nFirst replan, full vs subset batch: plan max {plan_gap*1000:.6f} mm, "
          f"weight max {weight_gap:.3e}")
    print("  torch", torch.__version__, "threads", torch.get_num_threads(),
          "MKL" if torch.backends.mkl.is_available() else "no MKL")

    prefix = f"history59_audit_{mode}_{seed}"
    history59_report.main(override={(mode, seed): fullrun}, prefix=prefix)
    changes = []
    for table, keys in TABLES.items():
        found = table_changes(read_table(RESULTS/f"history59_{table}.csv"),
                              read_table(OUT/f"{prefix}_{table}.csv"), keys)
        changes += [(table, *c) for c in found]
    save(f"{prefix}_changes", "table row_key column saved full",
         [[table, "|".join(key), column, old, new] for table, key, column, old, new in changes])
    print(f"\nPublished values that moved by 5e-6 or more: {len(changes)}")
    for c in changes[:40]:
        print("  ", c)

    result = verdict(rows, changes, repeat_rows)
    print("\nVerdict:", result, "(see the decision rule at the top of this file)")
    return result


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
