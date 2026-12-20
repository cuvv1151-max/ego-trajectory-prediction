"""Drive-paired comparisons for the adaptive scoring experiment."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.round9_batch import bind
from v3_reports import v36_report as prior
from v3_reports.v34_full_report import write
from v3_reports.v35_analysis import partition
from v3_reports.v37_adaptive import ARMS, CITIES, OUT, ROOT, full, r, verify


def contrasts(m2, d1, d2, d3):
    return {
        "D1-M2": d1 - m2,
        "D2-M2": d2 - m2,
        "D3-M2": d3 - m2,
        "D3-D1": d3 - d1,
        "D3-D2": d3 - d2,
        "interaction": (d3 - d1) - (d2 - m2),
    }


read_metrics = bind(prior.read_metrics, OUT=OUT)
summarize = bind(prior.summarize, contrasts=contrasts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.require(len(full.status()) == 18, "Missing original runs")
    _, key = r.audit()
    with (ROOT / "results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    with (ROOT / "results/v35_groups.csv").open() as f:
        expected = {(x["city"], x["cohort"], x["metric"]): float(x["delta"])
                    for x in csv.DictReader(f) if x["candidate"] == "M2"}
    rows = []
    checked = set()
    for city, path in zip(CITIES, args.maps):
        verify(city, path, key, ARMS)
        data = r.load(city)
        masks = partition(data, [int(x["clip_index"]) for x in cases if x["city"] == city])
        arrays = [read_metrics(city, arm) for arm in ("M2", *ARMS)]
        delta = arrays[0] - prior.read_metrics(city, "attention")
        for j, metric in enumerate(full.KEYS):
            for group, mask in masks.items():
                name = city, group, metric
                if name in expected:
                    np.testing.assert_allclose(delta[j][:, mask].mean(), expected[name],
                                               atol=1e-10, rtol=0)
                    checked.add(name)
        rows.extend(summarize(city, masks, data["parent"], arrays))
        del data
    r.require(checked == expected.keys() == {(x[0], x[2], x[3]) for x in rows}, "Cohort drift")
    write("v37_paired.csv", "city contrast cohort metric clips drives delta low high "
          "seed17 seed37 seed73 removed added removed_repeat added_repeat", rows)
    print("Verified M2 and exported", len(rows), "paired comparisons")


if __name__ == "__main__":
    main()
