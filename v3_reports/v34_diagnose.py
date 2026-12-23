"""Development-only paired off-map audit. Future labels are for analysis only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.evaluate_temporal import paired
from experiments.v2_data import check_map, load
from experiments.v2_dev_replay import index_for
from src.evaluation.replay import off_map
from v3.status import ROOT, RUNS, CITIES, JOBS, status

SEEDS = (17, 37, 73)


def turn_mask(pose):
    delta = pose[:, -1, 2] - pose[:, 0, 2]
    return np.abs(np.angle(np.exp(1j * delta))) >= np.pi / 6


def summarize(a, b, parents):
    """Each row is one clip, columns are matched seeds."""
    added = ~a & b
    removed = a & ~b
    diff = b.mean(1) - a.mean(1)
    delta, lo, hi, _ = paired(diff, parents)
    drives, ix = np.unique(parents, return_inverse=True)
    counts = np.bincount(ix)
    totals = np.bincount(ix, weights=diff)
    loo = (diff.sum()-totals)/(len(diff)-counts) if len(drives)>1 else [None]
    return dict(clips=len(a), drives=len(drives), added=added.sum(), removed=removed.sum(),
                repeat_added=(added.sum(1)>=2).sum(), repeat_removed=(removed.sum(1)>=2).sum(),
                reference_rate=a.mean(), attention_rate=b.mean(), delta=delta, low=lo, high=hi,
                leave_one_out_min=min(loo), leave_one_out_max=max(loo))


def audit(city, path, cases):
    check_map(path, city)
    d = load(city)
    layers, _ = index_for(path, city)
    pose = d["poses"][:, 4:]
    outside = off_map(pose, list(layers[1].values()) + layers[2])
    clean = ~outside[:, 1:].any(1)
    turn = turn_mask(pose)
    speed = np.linalg.norm(pose[:, 0, :2]-d["poses"][:, 3, :2], axis=1) / (
        d["times"][:, 4]-d["times"][:, 3])
    groups = dict(all=np.ones(len(clean), bool), logged_inside=clean, logged_outside=~clean,
                  turn=turn, other=~turn, low_speed=speed<2/3, moving=speed>=2/3,
                  inside_turn=clean & turn, inside_other=clean & ~turn)
    flags = {}
    for mode, seed in sorted(JOBS):
        with np.load(RUNS/f"{city}_{mode}_{seed}.npz") as z:
            for key in ("T", "parent"):
                np.testing.assert_array_equal(z[key], d[key])
            flags[mode, seed] = z["off_map"].astype(bool)
    for ref in ("flat", "mean"):
        a, b = [np.stack([flags[m, s] for s in SEEDS], axis=1) for m in (ref, "attention")]
        if ref == "flat":
            for label, flips in (("added", ~a & b), ("removed", a & ~b)):
                for i in np.flatnonzero(flips.sum(1) >= 2):
                    cases.append(dict(city=city, change=label, clip_index=i,
                                      drive_index=np.searchsorted(np.unique(d["parent"]), d["parent"][i]),
                                      seeds="|".join(str(s) for s in np.array(SEEDS)[flips[i]]),
                                      speed_mps=round(float(speed[i]), 4), turn=int(turn[i]),
                                      logged_inside=int(clean[i])))
        for group, mask in groups.items():
            if mask.any():
                yield dict(city=city, reference=ref, group=group,
                           **summarize(a[mask], b[mask], d["parent"][mask]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2, help="Boston then Singapore")
    args = parser.parse_args()
    if len(status()) != len(CITIES)*len(JOBS):
        raise SystemExit("Incomplete development replays")
    cases = []
    rows = [row for city, path in zip(CITIES, args.maps) for row in audit(city, path, cases)]
    with (ROOT/"results/v34_off_map.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT/"results/v34_cases.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["city", "change", "clip_index", "drive_index",
                                             "seeds", "speed_mps", "turn", "logged_inside"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)


if __name__ == "__main__":
    main()
