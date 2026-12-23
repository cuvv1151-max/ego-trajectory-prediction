"""Verify the full V3.8f matrix before writing any development comparisons."""
import argparse
from pathlib import Path

import numpy as np

from experiments.evaluate_temporal import paired
from experiments.round6_report import cohorts
from tools.round9_batch import bind, exclusive
from v3_reports.v34_full_report import write
from v3_reports.v35_analysis import FLAGS, transitions
from v3_reports.v36_report import read_metrics
from v3_reports.v38f_full import ARMS, CITIES, OUT, cv, full, r, verify


def summarize(city, parents, masks, baseline, variants):
    for name, arr in variants.items():
        if arr.shape != baseline.shape or arr.shape != (len(full.KEYS), 3, len(parents)):
            raise ValueError("Unpaired arrays")
        for j, metric in enumerate(full.KEYS):
            groups = ("hold","near","rolling") if metric == "reaches_2m" else ("all","hold","start","creep","moving")
            for label in groups:
                mask = masks[label]
                if not mask.any():
                    continue
                base, value = baseline[j][:, mask], arr[j][:, mask]
                delta = value-base
                drives = parents[mask]
                mean, low, high, _ = paired(delta.mean(0), drives)
                flips = transitions(delta) if metric in FLAGS else [""]*4
                yield [city, name, label, metric, len(drives), len(np.unique(drives)),
                       base.mean(), value.mean(), mean, low, high, *delta.mean(1), *flips]


def export(maps, key):
    rows = []
    for city, path in zip(CITIES, maps, strict=True):
        cv.verify(city, path, key, ("D3",))
        verify(city, path, key, ARMS)
        d = r.load(city)
        baseline = bind(read_metrics, OUT=cv.OUT)(city, "D3")
        variants = {arm: bind(read_metrics, OUT=OUT)(city, arm) for arm in ARMS}
        rows.extend(summarize(city, d["parent"], cohorts(d), baseline, variants))
    write("v38f_paired.csv", "city arm cohort metric clips drives cv value delta low high "
          "seed17 seed37 seed73 removed added removed_repeat added_repeat", rows)
    print("Exported", len(rows), "paired comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    with exclusive(OUT/"run.lock"):
        export(args.maps, r.audit()[1])
