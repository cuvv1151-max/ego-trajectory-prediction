"""Matched factorial analysis of the two V3.6 reranking terms."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.evaluate_temporal import paired
from v3_reports.v34_full_report import write
from v3_reports.v35_analysis import FLAGS, partition, transitions
from v3_reports.v36_ablation import ARMS, CITIES, OUT, ROOT, RUNS, SEEDS, full, r, verify


def contrasts(baseline, a1, a2, m2):
    return {
        "map_alone": a1 - baseline,
        "traffic_alone": a2 - baseline,
        "traffic_given_map": m2 - a1,
        "map_given_traffic": m2 - a2,
        "combined": m2 - baseline,
        "interaction": (m2 - a1) - (a2 - baseline),
    }


def read_metrics(city, arm):
    folder = {"attention": RUNS, "M2": full.OUT}.get(arm, OUT)
    rows = []
    for seed in SEEDS:
        with np.load(folder / f"{city}_{arm}_{seed}.npz") as z:
            rows.append([z[k].astype(float) for k in full.KEYS])
    return np.stack(rows, axis=1)


def summarize(city, masks, parents, arrays):
    for j, metric in enumerate(full.KEYS):
        for label, values in contrasts(*(a[j] for a in arrays)).items():
            for cohort, mask in masks.items():
                if not mask.any():
                    continue
                if metric == "reaches_2m" and cohort not in ("hold", "near", "rolling"):
                    continue
                delta = values[:, mask]
                clusters = parents[mask]
                mean, low, high, _ = paired(delta.mean(0), clusters)
                flips = [""] * 4
                if metric in FLAGS and label != "interaction":
                    flips = transitions(delta)
                yield [city, label, cohort, metric, len(clusters), len(set(clusters)),
                       mean, low, high, *delta.mean(1), *flips]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.require(len(full.status()) == 18, "Missing original runs")
    _, key = r.audit()
    with (ROOT / "results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    with (ROOT / "results/v35_groups.csv").open() as f:
        prior = {(x["city"], x["cohort"], x["metric"]): float(x["delta"])
                 for x in csv.DictReader(f) if x["candidate"] == "M2"}
    rows = []
    for city, path in zip(CITIES, args.maps):
        verify(city, path, key, ARMS)
        data = r.load(city)
        masks = partition(data, [int(x["clip_index"]) for x in cases if x["city"] == city])
        arrays = [read_metrics(city, arm) for arm in ("attention", *ARMS, "M2")]
        rows.extend(summarize(city, masks, data["parent"], arrays))
        del data
    combined = {(row[0], row[2], row[3]): row[6] for row in rows if row[1] == "combined"}
    r.require(combined.keys() == prior.keys(), "Cohort drift")
    for name, value in combined.items():
        np.testing.assert_allclose(value, prior[name], rtol=0, atol=1e-10)
    write("v36_paired.csv", "city contrast cohort metric clips drives delta low high "
          "seed17 seed37 seed73 removed added removed_repeat added_repeat", rows)
    print("Verified V3.5 agreement and exported", len(rows), "paired comparisons")


if __name__ == "__main__":
    main()
