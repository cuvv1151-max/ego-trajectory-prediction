"""Summarize paired V3.8h replays using only the published CSV inputs."""
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
ARMS = tuple(f"MAP{i}" for i in range(5))


def read(name):
    with (RESULTS / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def matrix(rows, size):
    result = {}
    for row in rows:
        key = (int(row["clip"]), int(row["seed"]))
        arm = row["arm"]
        cell = result.setdefault(key, {})
        if arm in cell or arm not in ARMS:
            raise ValueError("Unexpected or repeated map arm")
        cell[arm] = row
    if len(result) != size:
        raise ValueError("Wrong number of clips")
    for cell in result.values():
        if set(cell) != set(ARMS) or len({row["cohort"] for row in cell.values()}) != 1:
            raise ValueError("Incomplete or unmatched clip")
    return result


def summarize(city, group, pairs):
    def values(field, arm):
        return np.array([float(row[arm][field]) for row in pairs.values()])

    cohort = np.array([row["MAP0"]["cohort"] for row in pairs.values()])
    dev = group == "dev"
    if dev:
        n = len(pairs)
        samples = np.random.default_rng(3808).integers(n, size=(5000, n))
    for arm in ARMS:
        err = values("mean_error", arm)
        diff = err - values("mean_error", "MAP0")
        ci = np.quantile(diff[samples].mean(1), [.025,.975]) if dev else ["",""]
        out = [city, group, arm, len(pairs), err.mean(), diff.mean(), *ci,
               values("final_error",arm).mean()]
        for field in ("off_map","overlap"):
            ref = values(field,"MAP0")
            alt = values(field,arm)
            out.extend([int(alt.sum()), int((alt<ref).sum()), int((alt>ref).sum())])
        moved = values("reaches_2m",arm).astype(bool)
        hold, start = cohort=="hold", cohort=="start"
        yield out + [hold.sum(), (hold & moved).sum(), start.sum(), (start & ~moved).sum()]


def main():
    rows = read("v38h_replay.csv")
    cases = {(int(x["clip"]),int(x["seed"])) for x in read("v38g_forks.csv")}
    if len(rows) != 650:
        raise ValueError("Expected 650 paired-arm records")
    summary = []
    for city,group,n in (("boston","dev",30),("singapore","dev",95),("singapore","case",5)):
        subset = [x for x in rows if x["city"]==city and x["group"]==group]
        pairs = matrix(subset,n)
        if group=="case":
            if pairs.keys()!=cases or any(x["traffic"]!="ca" for x in subset):
                raise ValueError("Diagnostic cohort drift")
        elif any(x["traffic"]!="cv" or x["seed"]!="17" for x in subset):
            raise ValueError("Unexpected development setting")
        summary.extend(summarize(city,group,pairs))
    with (RESULTS/"v38h_summary.csv").open("w",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(("city group arm n mean_error delta lo hi final_error off_map removed_out "
                         "added_out overlap removed_hit added_hit holds false_starts starts missed_starts").split())
        writer.writerows(summary)


if __name__ == "__main__":
    main()
