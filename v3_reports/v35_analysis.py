"""V3.5 exploratory attribution of frozen development replay differences."""
import csv
import numpy as np

from experiments.evaluate_temporal import paired
from v3_reports.v34_full_report import groups, write
from v3_reports.v34_full import (CITIES, KEYS, OUT, ROOT, RUNS, SEEDS,
                                 inspect_run, source_key, status, r)

FLAGS = ("overlap", "off_map", "reaches_2m")


def transitions(delta):
    """Count matched seed events and unique clips with repeated flips."""
    wins, losses = (delta < 0).sum(0), (delta > 0).sum(0)
    return [wins.sum(), losses.sum(), (wins >= 2).sum(), (losses >= 2).sum()]


def partition(data, pilot):
    masks = groups(data, pilot)
    rest = masks["remainder"]
    parts = {k: masks[k] & rest for k in ("hold", "creep", "near", "rolling", "moving")}
    np.testing.assert_array_equal(np.sum(list(parts.values()), axis=0), rest.astype(int))
    return {k: masks[k] for k in ("all", "pilot", "remainder")} | parts


def load_runs(city, data, source):
    runs = {}
    for seed in SEEDS:
        with np.load(RUNS / f"{city}_attention_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"], data["T"])
            np.testing.assert_array_equal(z["parent"], data["parent"])
            weight, key = str(z["weights"]), str(z["inputs"])
            runs["baseline", seed] = {k: z[k].astype(float) for k in KEYS}
        for arm in ("M2", "M3"):
            path = OUT / f"{city}_{arm}_{seed}.npz"
            inspect_run(path, data["T"], data["parent"], weight, key)
            with np.load(path) as z:
                if str(z["source"]) != source:
                    raise ValueError(f"Source mismatch {path.name}")
                runs[arm, seed] = {k: z[k].astype(float) for k in KEYS}
    return runs


def extremes(city, data, rest, deltas):
    """One clip per drive per direction, ranked by the three-seed mean."""
    avg = deltas["mean_error"].mean(0)
    for label, sign in (("better", -1), ("worse", 1)):
        seen = set()
        for i in np.argsort(-sign * avg, kind="stable"):
            drive = data["parent"][i]
            if not rest[i] or drive in seen or sign * avg[i] <= 0:
                continue
            seen.add(drive)
            yield [city, label, i, avg[i], *deltas["mean_error"][:, i],
                   *[deltas[k][:, i].sum() for k in FLAGS[:2]]]
            if len(seen) == 5:
                break


def main():
    if len(status()) != 18:
        raise ValueError("Incomplete baseline")
    with (ROOT / "results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    with (ROOT / "results/v34d_paired.csv").open() as f:
        prior = {(x["city"], x["reference"], x["candidate"], x["cohort"], x["metric"]):
                 float(x["difference"]) for x in csv.DictReader(f) if x["seeds"] == "all seeds"}
    source = source_key()
    rows, examples, flags = [], [], []
    for city in CITIES:
        z = r.load(city)
        data = {k: z[k] for k in ("T", "parent", "poses", "times")}
        del z
        masks = partition(data, [int(x["clip_index"]) for x in cases if x["city"] == city])
        runs = load_runs(city, data, source)
        for ref, arm in (("baseline", "M2"), ("M2", "M3")):
            deltas = {k: np.stack([runs[arm, s][k] - runs[ref, s][k] for s in SEEDS])
                      for k in KEYS}
            if ref == "baseline":
                examples.extend(extremes(city, data, masks["remainder"], deltas))
                for k in FLAGS[:2]:
                    for i in np.flatnonzero(masks["remainder"] & (deltas[k] != 0).any(0)):
                        flags.append([city, i, k, *deltas[k][:, i], deltas["mean_error"][:, i].mean()])
            for group, mask in masks.items():
                parents = data["parent"][mask]
                if not len(parents):
                    continue
                for metric, values in deltas.items():
                    if metric == "reaches_2m" and group not in ("hold", "near", "rolling"):
                        continue
                    diff = values[:, mask]
                    mean, lo, hi, _ = paired(diff.mean(0), parents)
                    if group in ("all", "pilot", "remainder"):
                        np.testing.assert_allclose(mean, prior[city, ref, arm, group, metric],
                                                   atol=1e-7, rtol=0)
                    flips = transitions(diff) if metric in FLAGS else [""] * 4
                    rows.append([city, ref, arm, group, metric, len(parents), len(set(parents)),
                                 mean, lo, hi, *diff.mean(1), *flips])
    write("v35_groups.csv", "city reference candidate cohort metric clips drives delta low high "
          "seed17 seed37 seed73 removed added removed_repeat added_repeat", rows)
    write("v35_cases.csv", "city direction clip_index mean_delta seed17 seed37 seed73 "
          "overlap_net off_map_net", examples)
    write("v35_flips.csv", "city clip_index metric seed17 seed37 seed73 mean_error_delta", flags)
    print(len(rows), "contrasts,", len(examples), "development cases,", len(flags), "flag rows")


if __name__ == "__main__":
    main()

