"""Round 6a tables and the pre-registered verdict (docs/round6_protocol.md)."""
import numpy as np
import torch

from experiments.round6 import (ROOT, PARTS, MODES, SEEDS, METRICS, THREADS, check_lock, digest,
                                output)
from experiments.multicity_split import load
from experiments.evaluate_temporal import paired
from experiments.evaluate_multimodal import save
from src.evaluation.replay import groups

SYSTEMS = (*MODES, "student")
COMPARE = (("switch", "hard"), ("switch", "weighted"), ("weighted", "hard"),
           ("switch", "student"), ("hard", "student"), ("weighted", "student"))
TIE = 1e-6
# Fixed in the protocol before any replay: (name, subset, metric, statistic, test, threshold).
RULES = (("P1", "rolling", "reaches_2m", "lo", ">", 0.0),
         ("P2", "hold", "reaches_2m", "hi", "<=", 0.015),
         ("G1", "all", "overlap", "delta", "<=", 0.005),
         ("G2", "all", "off_map", "delta", "<=", 0.005))


def cohorts(d):
    g = groups(d)
    speed = np.linalg.norm(d["poses"][:, 4, :2]-d["poses"][:, 3, :2], axis=1)/(-d["times"][:, 3])
    g["near"] = g["start"] & (speed < .1)
    g["rolling"] = g["start"] & (speed >= .1)
    return g


def contrast(diff, parent):
    """Paired drive bootstrap plus lower/tied/higher drive counts robust to float noise."""
    mean, lo, hi, _ = paired(diff, parent)
    labels, ix = np.unique(parent, return_inverse=True)
    drive = np.bincount(ix, weights=diff)/np.bincount(ix)
    tied = np.abs(drive) <= TIE
    return [mean, lo, hi, int(((drive < 0) & ~tied).sum()), int(tied.sum()), int(((drive > 0) & ~tied).sum())]


def passes(value, test, threshold):
    return value > threshold if test == ">" else value <= threshold


def verdict(results):
    """results maps criterion name to pass/fail."""
    if all(results.values()):
        return "confirmed"
    if not (results["P2"] and results["G1"] and results["G2"]):
        return "rejected"
    return "not confirmed"


def gather(lock_id):
    """Concatenate both test parts for every system and seed, checking identities."""
    parts = [load(p) for p in PARTS]
    d = {k: np.concatenate([x[k] for x in parts]) for k in ("T", "parent", "poses", "times")}
    runs = {}
    for seed in SEEDS:
        for mode in MODES:
            chunks = []
            for part, x in zip(PARTS, parts):
                with np.load(output(part, mode, seed)) as z:
                    assert (z["seed"].item(), z["mode"].item(), z["part"].item()) == (seed, mode, part)
                    assert z["split"].item() == digest() and z["lock"].item() == lock_id
                    np.testing.assert_array_equal(z["T"], x["T"])
                    chunks.append({k: z[k].astype(float) for k in METRICS})
            for k in METRICS:
                runs.setdefault((mode, k), []).append(np.concatenate([c[k] for c in chunks]))
        chunks = []
        for part, x in zip(PARTS, parts):
            with np.load(ROOT/f"eval_{part}_{seed}.npz") as z:
                assert z["split"].item() == digest()
                np.testing.assert_array_equal(z["T"], x["T"])
                chunks.append({k: z["student/"+k].astype(float) for k in METRICS})
        for k in METRICS:
            runs.setdefault(("student", k), []).append(np.concatenate([c[k] for c in chunks]))
    for v in runs.values():
        assert len(v) == len(SEEDS) and all(x.shape == d["T"].shape and np.isfinite(x).all() for x in v)
    return d, runs


def tables(d, runs):
    g = cohorts(d)
    for name in ("rolling", "hold"):
        if not g[name].any():
            raise ValueError(f"No {name} clips in the test drives")
    rows, pairs = [], []
    for name, mask in g.items():
        for k in METRICS:
            if k == "reaches_2m" and name in ("moving", "all"):
                continue
            for system in SYSTEMS:
                v = np.stack(runs[system, k])[:, mask]
                for seed, x in zip((*SEEDS, "mean"), [*v, v.mean(0)]):
                    rows.append([name, k, system, seed, len(x), x.mean()])
            for system, ref in COMPARE:
                v, b = (np.stack(runs[s, k])[:, mask] for s in (system, ref))
                events = [int((v > b).sum()), int((v < b).sum())] if k == "reaches_2m" else ["", ""]
                pairs.append([name, k, system, ref, *contrast((v-b).mean(0), d["parent"][mask]), *events])
    return rows, pairs, {n: int(m.sum()) for n, m in g.items()}


def decide(pairs):
    index = {tuple(p[:4]): p for p in pairs}
    column = {"delta": 4, "lo": 5, "hi": 6}
    rows, results = [], {}
    for name, subset, metric, stat, test, threshold in RULES:
        value = index[subset, metric, "switch", "hard"][column[stat]]
        results[name] = passes(value, test, threshold)
        rows.append([name, subset, metric, stat, f"{test} {threshold}", value, results[name]])
    return rows, verdict(results)


def main():
    lock_id = check_lock()
    d, runs = gather(lock_id)
    rows, pairs, sizes = tables(d, runs)
    decision, result = decide(pairs)
    save("round6_scores", "subset metric system seed n value", rows)
    save("round6_pairs", "subset metric system ref delta lo hi drives_lower drives_tied drives_higher "
         "gained lost", pairs)
    save("round6_decision", "criterion subset metric statistic rule value passed",
         [*decision, ["verdict", "", "", "", "", result, ""]])
    print("clips", sizes, "drives", len(set(d["parent"])))
    for r in decision:
        print(" ", r[0], r[1], r[2], r[3], r[4], f"{r[5]:+.5f}", "pass" if r[6] else "FAIL")
    print("Verdict:", result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(THREADS)    # the lock records the thread count
    main()
