"""Navigation routes for the development clips of one city (docs/v2_dev.md).

    python -m experiments.v2_routes MAP SET SOURCE [SOURCE ...]

SET is a development set (boston, singapore), a Boston training part (train0 to train3) or a
Pittsburgh training part (pit0 to pit3), see experiments/v2_data.py. SOURCE is a nuPlan zip archive or a folder of .db logs that holds the
drives of SET. Only those drives' logs are opened. For each clip, the route is the sequence of
roadblocks the logged drive passes through over the 200 m after the clip's first planning tick
(src/datasets/route.py). The drive's pose at that tick must equal the clip's cached pose.

Writes artifacts/v2/routes_{SET}.npz and results/v2_routes_{SET}.json.
"""
from contextlib import closing
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np

from experiments.prepare_boston import parent
from experiments.v2_data import check_map, city, load, routes_path
from experiments.singapore_prepare import POSES
from src.datasets.route import DISTANCE, read_groups, route_ahead
from src.datasets.scene_context import MapIndex
from src.features.hdmap import read_map

REPO = Path(__file__).resolve().parents[1]
GAP = 1.  # seconds without a pose that end the logged part of a route


def logs(sources, drives):
    """(drive, name, reader) for every log of the given drives; refuses any other log."""
    found = []
    for source in map(Path, sources):
        if source.is_dir():
            for path in sorted(source.glob("*.db")):
                if parent(path.name) in drives:
                    found.append((parent(path.name), path.name, path.read_bytes))
        else:
            archive = zipfile.ZipFile(source)
            for name in sorted(n for n in archive.namelist() if n.endswith(".db")):
                if parent(name) in drives:
                    found.append((parent(name), name, lambda a=archive, n=name: a.read(n)))
    missing = drives - {d for d, _, _ in found}
    if missing:
        raise SystemExit(f"{len(missing)} drives of the set are not in the sources, e.g. {sorted(missing)[:3]}")
    return found


def drive_poses(readers):
    """Every lidar-synchronised ego pose of one drive, over all its logs, in time order."""
    rows = []
    for read in readers:
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(read())
            db.execute("pragma query_only=ON")
            for _, token, t, x, y, w, qx, qy, qz in db.execute(POSES):
                rows.append((t, token.hex(), x, y, np.arctan2(2*(w*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))))
    rows.sort()
    times = np.array([r[0] for r in rows], np.int64)
    keep = np.r_[True, np.diff(times) > 0]
    rows = [r for r, k in zip(rows, keep) if k]
    return (np.array([r[0] for r in rows], np.int64), {r[1]: j for j, r in enumerate(rows)},
            np.array([r[2:] for r in rows]))


def summary(values):
    values = np.asarray(values, float)
    return dict(mean=round(float(values.mean()), 3), p10=float(np.percentile(values, 10)),
                p50=float(np.percentile(values, 50)), p90=float(np.percentile(values, 90)))


def main(map_path, name, *sources):
    map_path = Path(map_path)
    check_map(map_path, city(name))
    d = load(name)
    layers = read_map(map_path)
    groups = read_groups(map_path)
    index = MapIndex.build(layers[0], groups)
    lines, graph = layers[0], layers[3]
    drives = set(d["parent"])
    by_drive = {}
    for drive, _, read in logs(sources, drives):
        by_drive.setdefault(drive, []).append(read)
    routes, covered = [None]*len(d["T"]), np.zeros(len(d["T"]))
    mismatched = 0
    for j, drive in enumerate(sorted(drives)):
        times, row, poses = drive_poses(by_drive[drive])
        gaps = np.flatnonzero(np.diff(times) > GAP*1e6)
        for i in np.flatnonzero(d["parent"] == drive):
            start = row[d["T"][i]]
            if not np.allclose(poses[start], d["poses"][i, 4], atol=1e-6):
                mismatched += 1
            end = gaps[gaps >= start]
            stop = end[0] + 1 if len(end) else len(poses)
            routes[i], covered[i] = route_ahead(poses[start:stop], index, groups, lines, graph)
        print(j+1, "of", len(drives), "drives", flush=True)
    if mismatched:
        raise SystemExit(f"{mismatched} clips do not match their drive's pose at the first planning tick")
    lengths = np.array([len(r) for r in routes])
    moved = np.linalg.norm(d["poses"][:, -1, :2] - d["poses"][:, 4, :2], axis=1)
    held = moved < .5
    routes_path(name).parent.mkdir(parents=True, exist_ok=True)
    flat = np.array([g for r in routes for g in r], np.int64)
    np.savez(routes_path(name), T=d["T"], roadblocks=flat, offsets=np.r_[0, lengths.cumsum()],
             covered=covered)
    record = dict(
        set=name, clips=int(len(routes)), drives=len(drives), distance_m=DISTANCE,
        share_without_route=float((lengths == 0).mean()),
        share_logged_to_full_distance=float((covered >= DISTANCE - 1).mean()),
        roadblocks=summary(lengths),
        # A route taken from the whole drive should look the same whether or not the vehicle
        # moved during the clip. Large differences here would mean the route leaks timing.
        held_clips=dict(count=int(held.sum()), roadblocks=summary(lengths[held]) if held.any() else None,
                        logged_m=summary(covered[held]) if held.any() else None),
        moving_clips=dict(count=int((~held).sum()), roadblocks=summary(lengths[~held]),
                          logged_m=summary(covered[~held])))
    out = REPO/"results"/f"v2_routes_{name}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print("wrote", out.relative_to(REPO))


if __name__ == "__main__":
    main(*sys.argv[1:])
