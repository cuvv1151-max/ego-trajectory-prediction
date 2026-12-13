"""Check replay summaries and export anonymous paired drive and event counts."""
import csv
from pathlib import Path
import shutil

import numpy as np
from experiments.evaluate_loop import align
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.holdout import MODELS, OUT, SEEDS, read_replay


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    d = read_replay("test")
    masks = groups(d)
    scores = {(r["model"], r["seed"], r["subset"], r["metric"]):float(r["value"])
              for r in read("holdout_scores")}
    pairs = read("holdout_paired")
    assert len(scores) == 400 and len(pairs) == 50
    for (model, seed, subset, metric), value in scores.items():
        if seed == "mean":
            np.testing.assert_allclose(value, np.mean([scores[model, str(i), subset, metric] for i in SEEDS]))
    for r in pairs:
        key = ("mean", r["subset"], r["metric"])
        np.testing.assert_allclose(scores[(MODELS[1], *key)] - scores[(MODELS[0], *key)],
                                   float(r["delta"]), atol=1e-12)
    changes, drives, joint = [], [], []
    for seed in SEEDS:
        with np.load(OUT / f"holdout_metrics_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"], d["idx"])
            np.testing.assert_array_equal(z["parent"], d["parent"])
            for name in MODELS:
                with np.load(OUT / f"holdout_{name}_{seed}.npz") as cache:
                    np.testing.assert_array_equal(cache["idx"], d["idx"])
                    xy = align(cache["trace"], d["times"][:, 4:])[:, :, :2]
                dist = np.linalg.norm(xy - xy[:, :1], axis=2)
                np.testing.assert_array_equal(dist.max(1) >= 2., z[name + "/reaches_2m"])
                np.testing.assert_allclose(np.linalg.norm(xy[:, 1:] - d["poses"][:, 5:, :2],
                                                          axis=2).mean(1), z[name + "/mean_error"])
            added = z["penalty_075/off_map"] > z["student/off_map"]
            changed = z["penalty_075/reaches_2m"] != z["student/reaches_2m"]
            joint.append([seed, added.sum(), (added & masks["hold"]).sum(), (added & changed).sum()])
            for subset, metric in [("start", "reaches_2m"), ("hold", "reaches_2m"),
                                   ("all", "overlap"), ("all", "off_map"),
                                   ("all", "mean_error"), ("all", "final_error")]:
                mask = masks[subset]
                a, b = [z[m + "/" + metric][mask] for m in MODELS]
                parents = d["parent"][mask]
                for m, v in zip(MODELS, (a, b)):
                    np.testing.assert_allclose(v.mean(), scores[m, str(seed), subset, metric])
                if metric not in ("mean_error", "final_error"):
                    changes.append([seed, subset, metric, len(a), int(a.sum()), int(b.sum()),
                                    int((b > a).sum()), int((b < a).sum())])
                for i, parent in enumerate(sorted(set(d["parent"]))):
                    g = parents == parent
                    if g.any():
                        drives.append([seed, i+1, subset, metric, g.sum(), a[g].mean(), b[g].mean()])
    save("holdout_changes", "seed subset metric episodes student candidate added removed", changes)
    save("holdout_drives", "seed drive subset metric episodes student candidate", drives)
    save("holdout_joint", "seed new_off_map during_hold crossing_changed", joint)
    for name in ("joint", "audit", "changes", "scores", "paired", "drives"):
        shutil.copyfile(OUT / f"holdout_{name}.csv", Path("results") / f"holdout_{name}.csv")


if __name__ == "__main__":
    main()
