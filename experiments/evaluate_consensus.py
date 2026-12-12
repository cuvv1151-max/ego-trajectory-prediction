"""Compare online ensembles against separate single-model replays."""
import csv
from pathlib import Path
import numpy as np

from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.evaluate_temporal import paired
from experiments.train_ppo import OUT, SEEDS, read_replay


def checked(path, d, prefix=""):
    with np.load(path) as z:
        for key in ("idx", "parent"):
            np.testing.assert_array_equal(d[key], z[key])
        if "trace" in z:
            np.testing.assert_allclose(z["trace"][:, 0, :3], d["poses"][:, 4])
        return {key[len(prefix):]:z[key] for key in z if key.startswith(prefix)
                and key not in ("idx", "parent", "trace")}


def main():
    d = read_replay("dev")
    masks, drives = groups(d), d["parent"]
    runs = {str(s):checked(OUT / f"reg_metrics_{s}.npz", d, "reg05/") for s in SEEDS}
    runs["single_avg"] = {k:np.mean([m[k] for m in runs.values()], axis=0)
                          for k in runs[str(SEEDS[0])]}
    with Path("results/reg_scores.csv").open() as f:
        for row in csv.DictReader(f):
            if row["model"] == "reg05":
                key = "single_avg" if row["seed"] == "mean" else row["seed"]
                values = runs[key][row["metric"]][masks[row["subset"]]]
                np.testing.assert_allclose(values.mean(), float(row["value"]), atol=1e-8)
    for mode in ("medoid", "mean"):
        runs[mode] = checked(OUT / f"ensemble_{mode}.npz", d)
        assert set(runs[mode]) == set(runs["single_avg"])
    scores, pairs, votes = [], [], []
    count = np.sum([runs[str(s)]["reaches_2m"] for s in SEEDS], axis=0)
    for group, g in masks.items():
        for name, metrics in runs.items():
            for k, v in metrics.items():
                scores.append([name, group, k, g.sum(), len(set(drives[g])), v[g].mean()])
        for mode, ref in (("medoid", "single_avg"), ("mean", "single_avg"), ("medoid", "mean")):
            for k, v in runs[mode].items():
                delta = v[g] - runs[ref][k][g]
                pairs.append([mode, ref, group, k, *paired(delta, drives[g])])
        for n in range(4):
            part = g & (count == n)
            votes.append([group, n, part.sum(), *(int(runs[m]["reaches_2m"][part].sum())
                                                  for m in ("medoid", "mean"))])
    save("ensemble_scores", "model subset metric episodes drives value", scores)
    save("ensemble_paired", "model reference subset metric delta low high drives_lower", pairs)
    save("ensemble_votes", "subset single_crossings episodes medoid_crossings mean_crossings", votes)


if __name__ == "__main__":
    main()
