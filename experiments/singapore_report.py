"""Round 6b tables and the amended verdict (docs/singapore.md, Amendment 1)."""
import json

import numpy as np
import torch

from experiments.singapore_eval import (SYSTEMS, SEEDS, METRICS, THREADS, check_lock, load_test,
                                        output)
from experiments.singapore_prepare import AMENDMENT
from experiments.round6_report import cohorts, contrast, passes
from experiments.history57 import logged_xy
from experiments.evaluate_multimodal import save

COMPARE = (("switch", "hard"), ("switch", "weighted"), ("weighted", "hard"),
           ("switch", "student"), ("hard", "student"), ("weighted", "student"))


def amended_rules():
    a = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    rules = tuple((r["name"], r["subset"], r["metric"], r["statistic"], r["test"], r["threshold"])
                  for r in a["rules"])
    return rules, a["minimum_drives"]


def verdict(results, drives, minimum):
    """drives maps each primary subset to its number of contributing drives."""
    if min(drives.values()) < minimum:
        return "inconclusive"
    if all(results.values()):
        return "confirmed"
    if not (results["P2"] and results["G1"] and results["G2"]):
        return "rejected"
    return "not confirmed"


def gather(lock_id, d):
    truth = logged_xy(d["times"], d["poses"], 4)
    runs = {}
    for seed in SEEDS:
        for system in SYSTEMS:
            with np.load(output(system, seed)) as z:
                assert (z["seed"].item(), z["system"].item(), z["lock"].item()) == (seed, system, lock_id)
                np.testing.assert_array_equal(z["T"], d["T"])
                values = {k: z[k].astype(float) for k in METRICS}
                values["ade_3s"] = np.linalg.norm(z["first"]-truth, axis=2).mean(1)
            for k, v in values.items():
                assert v.shape == d["T"].shape and np.isfinite(v).all()
                runs.setdefault((system, k), []).append(v)
    return runs


def tables(d, runs):
    g = cohorts(d)
    g["on_map"] = d["on_map"].astype(bool)
    metrics = (*METRICS, "ade_3s")
    rows, pairs = [], []
    for name, mask in g.items():
        if not mask.any():
            continue
        for k in metrics:
            if k == "reaches_2m" and name in ("moving", "all", "on_map"):
                continue
            for system in SYSTEMS:
                v = np.stack(runs[system, k])[:, mask]
                for seed, x in zip((*SEEDS, "mean"), [*v, v.mean(0)]):
                    rows.append([name, k, system, seed, len(x), len(set(d["parent"][mask])), x.mean()])
            for system, ref in COMPARE:
                v, b = (np.stack(runs[s, k])[:, mask] for s in (system, ref))
                events = [int((v > b).sum()), int((v < b).sum())] if k == "reaches_2m" else ["", ""]
                pairs.append([name, k, system, ref, *contrast((v-b).mean(0), d["parent"][mask]), *events])
    sizes = {n: (int(m.sum()), len(set(d["parent"][m]))) for n, m in g.items()}
    return rows, pairs, sizes


def decide(pairs, sizes, rules, minimum):
    index = {tuple(p[:4]): p for p in pairs}
    column = {"delta": 4, "lo": 5, "hi": 6}
    rows, results = [], {}
    for name, subset, metric, stat, test, threshold in rules:
        key = (subset, metric, "switch", "hard")
        value = index[key][column[stat]] if key in index else float("nan")
        results[name] = key in index and passes(value, test, threshold)
        rows.append([name, subset, metric, stat, f"{test} {threshold}", value, results[name]])
    drives = {s: sizes.get(s, (0, 0))[1] for s in ("rolling", "hold")}
    return rows, verdict(results, drives, minimum), drives


def main():
    lock_id = check_lock()
    d = load_test()
    rules, minimum = amended_rules()
    runs = gather(lock_id, d)
    rows, pairs, sizes = tables(d, runs)
    decision, result, drives = decide(pairs, sizes, rules, minimum)
    save("singapore_scores", "subset metric system seed n drives value", rows)
    save("singapore_pairs", "subset metric system ref delta lo hi drives_lower drives_tied "
         "drives_higher gained lost", pairs)
    save("singapore_decision", "criterion subset metric statistic rule value passed",
         [*decision, ["drives", "rolling", "", "", f">= {minimum}", drives["rolling"], drives["rolling"] >= minimum],
          ["drives", "hold", "", "", f">= {minimum}", drives["hold"], drives["hold"] >= minimum],
          ["verdict", "", "", "", "", result, ""]])
    print("clips and drives", sizes)
    for r in decision:
        print(" ", r[0], r[1], r[2], r[3], r[4], f"{r[5]:+.5f}", "pass" if r[6] else "FAIL")
    print("Verdict:", result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    main()
