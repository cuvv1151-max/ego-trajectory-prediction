"""Round 6b ingestion: one eligible window per scene from the 50 locked Singapore drives.

    python -m experiments.singapore_prepare ARCHIVE MAP

Run after `singapore_freeze --archive` has written the local selection. Checks the public
freeze, Amendment 1, the exclusion list, the archive inventory, each database's location and
internal log name, drive membership, and scene and anchor disjointness from all prior data.
Stops on any mismatch before writing. Writes the local test cache once, plus a public
aggregate summary without drive or scene identifiers.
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
import yaml

from experiments.prepare_boston import indices, parent
from experiments.singapore_freeze import CONFIG, PUBLIC, LOCAL, encode, sha, require
from src.features.hdmap import read_map, map_zone, match

REPO = Path(__file__).resolve().parents[1]
AMENDMENT = REPO/"results"/"singapore_amendment.json"
SUMMARY = REPO/"results"/"singapore_ingest.json"
TEST = LOCAL/"test"
POSES = ("select l.scene_token,l.token,l.timestamp,e.x,e.y,e.qw,e.qx,e.qy,e.qz "
         "from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp")
REASON = "no eligible window under the Boston sampling rule"


def normalised(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def checked_selection():
    """Configuration, selection and exclusions, verified against the public freeze."""
    record = json.loads(PUBLIC.read_text(encoding="utf-8"))
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    require(amendment["freeze_sha256"] == normalised(PUBLIC), "Amendment does not pin the current freeze")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    require(record["protocol"] == cfg, "Configuration changed after the freeze")
    path = LOCAL/"selection.json"
    require(path.exists(), "Run singapore_freeze with --archive first")
    selection = json.loads(path.read_text(encoding="utf-8"))
    require(selection["freeze"] == sha(encode(record).encode()), "Selection was made under another freeze")
    exclusions = json.loads((LOCAL/"exclude.json").read_text(encoding="utf-8"))
    require(sha(encode(exclusions).encode()) == record["exclusion_sha256"], "Exclusion list changed")
    chosen = selection["chosen"]
    require(len(chosen) == len(set(chosen)) == cfg["test_drives"], "Selection size")
    require(set(chosen).isdisjoint(exclusions["parent"]), "Selected drive was used before")
    return cfg, selection, exclusions


def extract(db, name, location, acc):
    """Append every eligible episode of one database to acc, exactly as the Boston extraction."""
    loc, logfile = db.execute("select location, logfile from log").fetchone()
    require(loc == location, f"{name}: location {loc!r}")
    require(logfile == Path(name).stem, f"{name}: internal log name {logfile!r}")
    records = {}
    for s, k, t, *row in db.execute(POSES):
        if s:
            records.setdefault(s, []).append((k, t, row))
    cars = {k: i+1 for i, (k,) in enumerate(db.execute(
        "select t.token from track t join category g on t.category_token=g.token "
        "where g.name='vehicle' order by t.token"))}
    rejected, accepted = Counter(), 0
    for s, rows in records.items():
        ts = np.array([r[1] for r in rows])
        ids = indices(ts)
        if ids is None:
            rejected[REASON] += 1
            continue
        x, y, w, qx, qy, qz = np.array([rows[k][2] for k in ids]).T
        yaw = np.arctan2(2*(w*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        acc["poses"].append(np.column_stack([x, y, yaw]))
        acc["times"].append((ts[ids]-ts[ids[4]])/1e6)
        acc["T"].append(rows[ids[4]][0].hex())
        acc["S"].append(s.hex())
        acc["parent"].append(parent(name))
        for k in ids:
            for tr, *box in db.execute("select track_token,x,y,yaw,length,width from lidar_box "
                                       "where lidar_pc_token=?", (rows[k][0],)):
                if tr in cars:
                    acc["boxes"].append([cars[tr], *box])
            acc["offsets"].append(len(acc["boxes"]))
        accepted += 1
    return dict(database=Path(name).name, parent=parent(name), scenes=len(records),
                accepted=accepted, rejected=dict(rejected))


def write_once(path, value):
    text = encode(value)
    if path.exists():
        require(json.loads(path.read_text(encoding="utf-8")) == value, f"Frozen content changed: {path}")
    else:
        path.write_bytes(text.encode("utf-8"))


def prepare(archive, map_path):
    cfg, selection, exclusions = checked_selection()
    dest = TEST/"replay.npz"
    require(not dest.exists(), "The Singapore test cache already exists; ingestion runs once")
    with closing(sqlite3.connect(Path(map_path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        require(32600+map_zone(db) == cfg["map_epsg"], "Wrong map region")
    layers = read_map(Path(map_path))
    chosen = set(selection["chosen"])
    acc = dict(poses=[], times=[], T=[], S=[], parent=[], boxes=[], offsets=[0])
    databases = []
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".db"))
        require(sha(encode(names).encode()) == selection["inventory"], "Archive inventory changed")
        files = [n for n in names if parent(n) in chosen]
        require({parent(n) for n in files} == chosen, "A selected drive is missing from the archive")
        for j, name in enumerate(files):
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(z.read(name))
                db.execute("pragma query_only=ON")
                databases.append(extract(db, name, cfg["city"], acc))
            print(j+1, "of", len(files), "databases,", len(acc["T"]), "episodes", flush=True)
    n = len(acc["T"])
    require(n > 0 and len(set(acc["T"])) == len(set(acc["S"])) == n, "Duplicate or missing episodes")
    require(set(acc["parent"]) <= chosen, "Episode outside the selection")
    for key in ("S", "T"):
        clash = set(acc[key]) & set(exclusions[key])
        require(not clash, f"{len(clash)} {key} identifiers overlap prior data")
    poses = np.array(acc["poses"])
    times = np.array(acc["times"])
    boxes = np.asarray(acc["boxes"], dtype=float)
    require(np.isfinite(poses).all() and np.isfinite(times).all(), "Non-finite poses")
    require(np.isfinite(boxes).all() and (boxes[:, 4:] > 0).all(), "Invalid boxes")
    require(len(acc["offsets"]) == 1+65*n, "Box offsets")
    road, _, _, _ = match(poses[:, 4, :2], poses[:, 4, 2], *layers[:3])
    on_map = road != 0
    TEST.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name+".partial")
    with open(tmp, "wb") as f:
        np.savez(f, idx=np.arange(n), T=acc["T"], S=acc["S"], parent=acc["parent"], boxes=boxes,
                 offsets=acc["offsets"], poses=poses, times=times, on_map=on_map,
                 total=sum(r["scenes"] for r in databases))
    os.replace(tmp, dest)
    rejected = Counter()
    for r in databases:
        rejected.update(r["rejected"])
    write_once(TEST/"ingest.json", dict(databases=databases, selection=sha(encode(selection).encode())))
    summary = dict(protocol=cfg["protocol"], amendment=1, drives=len(chosen), databases=len(files),
                   scenes=sum(r["scenes"] for r in databases), episodes=n, rejected=dict(rejected),
                   initial_pose_on_map=int(on_map.sum()), inventory=selection["inventory"],
                   selection_sha256=sha(encode(selection).encode()),
                   cache_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    write_once(SUMMARY, summary)
    print({k: v for k, v in summary.items() if k not in ("inventory", "selection_sha256", "cache_sha256")})
    print("Commit and push results/singapore_ingest.json before locking the evaluation")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
