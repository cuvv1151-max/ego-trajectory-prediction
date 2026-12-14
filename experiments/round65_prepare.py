"""Round 6.5 ingestion of a Singapore reserve part (docs/round65_plan.md).

    python -m experiments.round65_prepare development ARCHIVE MAP

Uses the same extraction as round 6b (one eligible window per scene) and also keeps the raw
traffic light statuses of the decision frames. The holdout part stays sealed until the
confirmation lock has been pushed. Writes the local cache once and a public aggregate summary.
"""
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import zipfile

import numpy as np

from experiments.prepare_boston import indices, parent
from experiments.prepare_signals import FRAMES
from experiments.round65_split import PUBLIC as SPLIT, write_once
from experiments.singapore_freeze import LOCAL, encode, sha, require
from experiments.singapore_prepare import POSES, TEST, checked_selection, extract
from src.features.hdmap import map_zone, match, read_map

REPO = Path(__file__).resolve().parents[1]
PARTS = ("development", "holdout")
LOCK = REPO/"results"/"round65_lock.json"


def folder(part):
    return LOCAL/"round65"/part


def summary_path(part):
    return REPO/"results"/f"round65_{part}_ingest.json"


def drives(part):
    """Drive list of one part, verified against the public split record and the selection."""
    require(part in PARTS, f"Unknown part {part!r}")
    require(part != "holdout" or LOCK.exists(), "The holdout stays sealed until the confirmation lock is pushed")
    cfg, selection, exclusions = checked_selection()
    record = json.loads(SPLIT.read_text(encoding="utf-8"))
    local = json.loads((LOCAL/"round65_split.json").read_text(encoding="utf-8"))
    require(record["selection_sha256"] == sha(encode(selection).encode()), "Selection changed after the split")
    for name, value in local.items():
        require(record["sha256"][name] == sha(encode(value).encode()), f"Local {name} list differs from the record")
    chosen = local[part]
    require(set(chosen) <= set(selection["reserve"]) and set(chosen).isdisjoint(selection["chosen"]),
            "Part outside the reserve")
    require(set(chosen).isdisjoint(exclusions["parent"]), "Part overlaps prior data")
    return cfg, selection, exclusions, chosen


def signal_rows(db, first, acc):
    """Statuses at the decision frames of the episodes extract just appended, from index first."""
    records = {}
    for s, k, t, *_ in db.execute(POSES):
        if s:
            records.setdefault(s, []).append((k, t))
    need, i = {}, first
    for s, rows in records.items():
        ids = indices(np.array([r[1] for r in rows]))
        if ids is None:
            continue
        require(rows[ids[4]][0].hex() == acc["T"][i] and s.hex() == acc["S"][i], "Signal frames out of step")
        for h, k in enumerate(ids[FRAMES]):
            need[rows[k][0]] = (i, h)
        i += 1
    require(i == len(acc["T"]), "Signal frames out of step")
    for k, c, state in db.execute("select lidar_pc_token,lane_connector_id,status from traffic_light_status"):
        if k in need and c is not None:
            acc["signals"].append((*need[k], c, state or "unknown"))


def prepare(part, archive, map_path):
    cfg, selection, exclusions, chosen = drives(part)
    dest = folder(part)/"replay.npz"
    require(not dest.exists(), f"The {part} cache already exists; ingestion runs once")
    with closing(sqlite3.connect(Path(map_path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        require(32600+map_zone(db) == cfg["map_epsg"], "Wrong map region")
    layers = read_map(Path(map_path))
    acc = dict(poses=[], times=[], T=[], S=[], parent=[], boxes=[], offsets=[0], signals=[])
    databases = []
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".db"))
        require(sha(encode(names).encode()) == selection["inventory"], "Archive inventory changed")
        files = [n for n in names if parent(n) in set(chosen)]
        require({parent(n) for n in files} == set(chosen), "A drive of this part is missing from the archive")
        for j, name in enumerate(files):
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(z.read(name))
                db.execute("pragma query_only=ON")
                first = len(acc["T"])
                databases.append(extract(db, name, cfg["city"], acc))
                signal_rows(db, first, acc)
            print(j+1, "of", len(files), "databases,", len(acc["T"]), "episodes", flush=True)
    n = len(acc["T"])
    require(n > 0 and len(set(acc["T"])) == len(set(acc["S"])) == n, "Duplicate or missing episodes")
    require(set(acc["parent"]) <= set(chosen), "Episode outside the part")
    with np.load(TEST/"replay.npz") as old:
        earlier = dict(T=set(old["T"]), S=set(old["S"]))
    for key in ("S", "T"):
        require(not set(acc[key]) & set(exclusions[key]), f"{key} identifiers overlap prior data")
        require(not set(acc[key]) & earlier[key], f"{key} identifiers overlap the round 6b test drives")
    poses, times = np.array(acc["poses"]), np.array(acc["times"])
    boxes = np.asarray(acc["boxes"], dtype=float)
    require(np.isfinite(poses).all() and np.isfinite(times).all(), "Non-finite poses")
    require(np.isfinite(boxes).all() and (boxes[:, 4:] > 0).all(), "Invalid boxes")
    require(len(acc["offsets"]) == 1+65*n, "Box offsets")
    road, _, _, _ = match(poses[:, 4, :2], poses[:, 4, 2], *layers[:3])
    on_map = road != 0
    folder(part).mkdir(parents=True, exist_ok=True)
    ep, h, c, state = zip(*acc["signals"]) if acc["signals"] else ((), (), (), ())
    np.savez(folder(part)/"signals.npz", T=acc["T"], times=times[:, FRAMES], episode=np.array(ep, int),
             frame=np.array(h, int), connector=np.array(c, int), status=np.array(state, str))
    tmp = dest.with_name(dest.name+".partial")
    with open(tmp, "wb") as f:
        np.savez(f, idx=np.arange(n), T=acc["T"], S=acc["S"], parent=acc["parent"], boxes=boxes,
                 offsets=acc["offsets"], poses=poses, times=times, on_map=on_map,
                 total=sum(r["scenes"] for r in databases))
    os.replace(tmp, dest)
    rejected = Counter()
    for r in databases:
        rejected.update(r["rejected"])
    write_once(folder(part)/"ingest.json", dict(databases=databases, part=part, drives=sorted(chosen)))
    summary = dict(plan="docs/round65_plan.md", part=part, drives=len(chosen), databases=len(files),
                   scenes=sum(r["scenes"] for r in databases), episodes=n, rejected=dict(rejected),
                   initial_pose_on_map=int(on_map.sum()), signal_records=len(acc["signals"]),
                   split_sha256=json.loads(SPLIT.read_text(encoding="utf-8"))["sha256"][part],
                   cache_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    write_once(summary_path(part), summary)
    print({k: v for k, v in summary.items() if not k.endswith("sha256")})


def load_part(part):
    with np.load(folder(part)/"replay.npz") as z:
        d = dict(z)
    _, _, _, chosen = drives(part)
    require(set(d["parent"]) <= set(chosen), "Cache does not match the part")
    summary = json.loads(summary_path(part).read_text(encoding="utf-8"))
    require(summary["cache_sha256"] == hashlib.sha256((folder(part)/"replay.npz").read_bytes()).hexdigest(),
            "Cache changed after ingestion")
    return d


if __name__ == "__main__":
    prepare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
