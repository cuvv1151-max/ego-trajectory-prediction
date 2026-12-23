"""Verify matched full development runs and bootstrap paired drives."""
import csv
import numpy as np

from experiments.round6_report import cohorts
from experiments.round65_calibrate import table
from v3_reports.v34_full import (ARMS, CITIES, KEYS, OUT, ROOT, RUNS, SEEDS,
                                 inspect_run, r, source_key, status)


def groups(data, ids):
    ids = np.asarray(ids, int)
    n = len(data["parent"])
    if len(set(ids)) != len(ids) or np.any((ids < 0) | (ids >= n)):
        raise ValueError("Invalid case indices")
    pilot = np.zeros(n, bool)
    pilot[ids] = True
    g = cohorts(data)
    g.update(pilot=pilot, remainder=~pilot, remainder_hold=g["hold"] & ~pilot)
    return g


def results(city, data, cases, source):
    g = groups(data, [int(c["clip_index"]) for c in cases if c["city"] == city])
    runs, timing = {}, []
    for seed in SEEDS:
        with np.load(RUNS/f"{city}_attention_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"], data["T"])
            np.testing.assert_array_equal(z["parent"], data["parent"])
            weight, key = str(z["weights"]), str(z["inputs"])
            runs["baseline",seed] = {k:z[k] for k in KEYS}
        for arm in ARMS:
            path = OUT/f"{city}_{arm}_{seed}.npz"
            inspect_run(path, data["T"], data["parent"], weight, key)
            with np.load(path) as z:
                r.require(str(z["source"]) == source, "Source mismatch")
                ms = z["score_ms"]
                r.require(ms.shape == (12,) and np.isfinite(ms).all() and (ms>=0).all(), "Timing")
                timing.append([city,arm,seed,len(data["T"]),int(z["switches"].sum()),
                               np.median(ms),np.quantile(ms,.95),ms.mean()/len(data["T"])])
                runs[arm,seed] = {k:z[k] for k in KEYS}
    wanted = [(group, metric) for group in ("all","remainder","pilot")
              for metric in KEYS if metric != "reaches_2m"]
    wanted.extend((group,"reaches_2m") for group in ("hold","remainder_hold","near","rolling"))
    rows = []
    for pair in (("baseline","M2"), ("baseline","M3"), ("M2","M3")):
        for item in table(data,g,runs,wanted,pair):
            rows.append([city,*pair,*item])
    return rows, timing


def write(name, fields, rows):
    path = ROOT/"results"/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)
    tmp.replace(path)


def main():
    r.require(len(status())==18, "Missing baseline")
    with (ROOT/"results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    paired, times = [], []
    source = source_key()
    for city in CITIES:
        rows, timing = results(city, r.load(city), cases, source)
        paired.extend(rows)
        times.extend(timing)
    write("v34d_paired.csv", "city reference candidate seeds cohort metric clips drives reference_value "
          "candidate_value difference low high drives_lower drives_tied drives_higher", paired)
    write("v34d_timing.csv", "city arm seed clips switches median_batch_ms p95_batch_ms mean_ms_per_clip", times)
    print("Verified and exported paired comparisons and incremental reranking timings")


if __name__ == "__main__":
    main()
