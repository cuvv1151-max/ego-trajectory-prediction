"""Development only. Compare paired replays with the existing drive bootstrap."""
import csv

import numpy as np

from experiments.round6_report import cohorts
from experiments.round65_calibrate import table
from experiments.round8_mpc import ROWS
from experiments.v2_data import load
from v3.status import CITIES, JOBS, KEYS, ROOT, RUNS, status

PAIRS = (("flat", "mean"), ("flat", "attention"), ("mean", "attention"))


def compare(city, data, runs):
    groups = cohorts(data)
    for reference, candidate in PAIRS:
        for row in table(data, groups, runs, ROWS, (reference, candidate)):
            yield [city, reference, candidate, row[0].replace(" ", "_"), *row[1:]]


def main():
    if len(status()) != len(CITIES) * len(JOBS):
        raise SystemExit("Incomplete replays. No paired report written.")
    rows = []
    for city in CITIES:
        data = load(city)
        runs = {}
        for mode, seed in sorted(JOBS):
            with np.load(RUNS / f"{city}_{mode}_{seed}.npz") as archive:
                for field in ("T", "parent"):
                    np.testing.assert_array_equal(archive[field], data[field])
                runs[mode, seed] = {k: archive[k] for k in KEYS}
        rows.extend(compare(city, data, runs))
    with (ROOT / "results/v33_paired.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["city", "reference", "candidate", "seeds", "cohort", "metric",
                         "clips", "drives", "reference_value", "candidate_value", "difference",
                         "low", "high", "drives_lower", "drives_tied", "drives_higher"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
