"""Round 7 ingestion of the 70 sealed Singapore test drives (docs/round7_plan.md).

    python -m experiments.round7_prepare ARCHIVE MAP

Same extraction as rounds 6b and 6.5, including the traffic light statuses. Refuses to run
until results/round7_lock.json exists. Writes the local cache once and a public summary.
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

from experiments.prepare_boston import parent
from experiments.prepare_signals import FRAMES
from experiments.round65_prepare import folder as round65, signal_rows
from experiments.round65_split import write_once
from experiments.round7_split import PUBLIC as SPLIT
from experiments.singapore_freeze import LOCAL, encode, sha, require
from experiments.singapore_prepare import TEST as ROUND6B, checked_selection, extract
from src.features.hdmap import map_zone, match, read_map

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO/"results"/"round7_lock.json"
FOLDER = LOCAL/"round7"/"test"
SUMMARY = REPO/"results"/"round7_test_ingest.json"


def drives():
    """The round 7 test drives, verified against the public split record and every earlier part."""
    require(LOCK.exists(), "The round 7 test drives stay sealed until the round 7 lock is pushed")
    cfg, selection, exclusions = checked_selection()
    record = json.loads(SPLIT.read_text(encoding="utf-8"))
    local = json.loads((LOCAL/"round7_split.json").read_text(encoding="utf-8"))
    for name, value in local.items():
        require(record["sha256"][name] == sha(encode(value).encode()), f"Local {name} list differs from the record")
    earlier = json.loads((LOCAL/"round65_split.json").read_text(encoding="utf-8"))
    chosen = local["test"]
    require(set(chosen) <= set(selection["reserve"]), "Test drive outside the reserve")
    require(set(chosen).isdisjoint(selection["chosen"]), "Overlap with round 6b")
    require(set(chosen).isdisjoint(earlier["development"]) and set(chosen).isdisjoint(earlier["holdout"]),
            "Overlap with round 6.5")
    require(set(chosen).isdisjoint(exclusions["parent"]), "Overlap with prior data")
    return cfg, selection, exclusions, chosen


def prepare(archive, map_path):
    cfg, selection, exclusions, chosen = drives()
    dest = FOLDER/"replay.npz"
    require(not dest.exists(), "The round 7 test cache already exists; ingestion runs once")
    with closing(sqlite3.connect(Path(map_path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        require(32600+map_zone(db) == cfg["map_epsg"], "Wrong map region")
    layers = read_map(Path(map_path))
    acc = dict(poses=[], times=[], T=[], S=[], parent=[], boxes=[], offsets=[0], signals=[])
    databases = []
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".db"))
        require(sha(encode(names).encode()) == selection["inventory"], "Archive inventory changed")
        files = [n for n in names if parent(n) in set(chosen)]
        require({parent(n) for n in files} == set(chosen), "A test drive is missing from the archive")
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
    require(set(acc["parent"]) <= set(chosen), "Episode outside the test drives")
    for key in ("S", "T"):
        require(not set(acc[key]) & set(exclusions[key]), f"{key} identifiers overlap prior data")
    for cache in (ROUND6B/"replay.npz", round65("development")/"replay.npz", round65("holdout")/"replay.npz"):
        with np.load(cache) as old:
            for key in ("S", "T"):
                require(not set(acc[key]) & set(old[key]), f"{key} identifiers overlap {cache.parent.name}")
    poses, times = np.array(acc["poses"]), np.array(acc["times"])
    boxes = np.asarray(acc["boxes"], dtype=float)
    require(np.isfinite(poses).all() and np.isfinite(times).all(), "Non-finite poses")
    require(np.isfinite(boxes).all() and (boxes[:, 4:] > 0).all(), "Invalid boxes")
    require(len(acc["offsets"]) == 1+65*n, "Box offsets")
    road, _, _, _ = match(poses[:, 4, :2], poses[:, 4, 2], *layers[:3])
    on_map = road != 0
    FOLDER.mkdir(parents=True, exist_ok=True)
    ep, h, c, state = zip(*acc["signals"]) if acc["signals"] else ((), (), (), ())
    np.savez(FOLDER/"signals.npz", T=acc["T"], times=times[:, FRAMES], episode=np.array(ep, int),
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
    write_once(FOLDER/"ingest.json", dict(databases=databases, drives=sorted(chosen)))
    summary = dict(plan="docs/round7_plan.md", part="test", drives=len(chosen), databases=len(files),
                   scenes=sum(r["scenes"] for r in databases), episodes=n, rejected=dict(rejected),
                   initial_pose_on_map=int(on_map.sum()), signal_records=len(acc["signals"]),
                   split_sha256=json.loads(SPLIT.read_text(encoding="utf-8"))["sha256"]["test"],
                   cache_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    write_once(SUMMARY, summary)
    print({k: v for k, v in summary.items() if not k.endswith("sha256")})


def load_test():
    _, _, _, chosen = drives()
    with np.load(FOLDER/"replay.npz") as z:
        d = dict(z)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    require(summary["cache_sha256"] == hashlib.sha256((FOLDER/"replay.npz").read_bytes()).hexdigest(),
            "Test cache changed after ingestion")
    require(summary["split_sha256"] == json.loads(SPLIT.read_text(encoding="utf-8"))["sha256"]["test"],
            "Ingestion summary does not match the split record")
    require(set(d["parent"]) <= set(chosen), "Cache does not match the test drives")
    return d


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
