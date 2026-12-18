"""Confirmation input builder. Requires a public lock. No planning or scoring."""
import hashlib
import json
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.round65_prepare import extract, signal_rows, POSES, FRAMES
from experiments.v2_routes import GAP, read_groups, route_ahead, MapIndex
from src.features.hdmap import match
from tools import round9_batch as batch, round9_map as vegas, round9_lock as lock
from tools.round9_split import ROOT, SPLIT, sha, read, require, inv

OUT = ROOT/"artifacts/v2/vegas_test"
MANIFEST = ROOT/"results/round9_test_ingest.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(path, acc, trace):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("pragma trusted_schema=off")
        require(db.execute("select location,logfile from log").fetchall() ==
                [("las_vegas", path.stem)], "Unexpected log")
        first = len(acc["T"])
        report = extract(db, path.name, "las_vegas", acc)
        signal_rows(db, first, acc)
        before = len(trace)
        for _, token, t, x, y, w, a, b, c in db.execute(POSES):
            trace.append((t, token.hex(), x, y, np.arctan2(2*(w*c+a*b), 1-2*(b*b+c*c))))
        require(len(trace)-before == db.execute("select count(*) from lidar_pc").fetchone()[0] > 0,
                "Invalid pose join")
    return report


def arrays(acc, trace, layers, groups, index, total):
    n = len(acc["T"])
    poses = np.asarray(acc["poses"], float).reshape(n,65,3)
    times = np.asarray(acc["times"], float).reshape(n,65)
    boxes = np.asarray(acc["boxes"], float).reshape(-1,6)
    require(len(acc["offsets"]) == 1+65*n and np.isfinite(poses).all() and
            np.isfinite(times).all() and np.isfinite(boxes).all() and
            (boxes[:,4:] > 0).all(), "Invalid clip")
    road = match(poses[:,4,:2], poses[:,4,2], *layers[:3])[0] if n else np.empty(0, int)
    trace.sort()
    unique = [r for i,r in enumerate(trace) if not i or trace[i-1][0] != r[0]]
    ticks = np.array([r[0] for r in unique], np.int64)
    rows = {r[1]: i for i,r in enumerate(unique)}
    xyz = np.array([r[2:] for r in unique])
    gaps = np.flatnonzero(np.diff(ticks) > GAP*1e6)+1
    blocks, offsets, covered = [], [0], []
    for i, token in enumerate(acc["T"]):
        start = rows[token]
        require(np.allclose(xyz[start], poses[i,4], atol=1e-6), "Route mismatch")
        ends = gaps[gaps > start]
        route, distance = route_ahead(xyz[start:ends[0] if len(ends) else None],
                                      index, groups, layers[0], layers[3])
        blocks.extend(route)
        offsets.append(len(blocks))
        covered.append(distance)
    ep, h, c, state = zip(*acc["signals"]) if acc["signals"] else ((),(),(),())
    tokens = np.asarray(acc["T"], str)
    return dict(
        replay=dict(idx=np.arange(n), T=tokens, S=np.asarray(acc["S"],str),
                    parent=np.asarray(acc["parent"],str), boxes=boxes, offsets=acc["offsets"],
                    poses=poses, times=times, on_map=road!=0, total=total),
        signals=dict(T=tokens, times=times[:,FRAMES], episode=np.array(ep,int),
                     frame=np.array(h,int), connector=np.array(c,int), status=np.array(state,str)),
        routes=dict(T=tokens, roadblocks=np.array(blocks,np.int64), offsets=np.array(offsets),
                    covered=np.array(covered,float)))


def drive_cache(drive, pairs, context, key):
    folder = OUT/drive
    if not folder.exists():
        require(shutil.disk_usage(OUT).free > 12_000_000_000, "Low disk space")
        acc = dict(poses=[], times=[], T=[], S=[], parent=[], boxes=[], offsets=[0], signals=[])
        trace, databases = [], []
        with TemporaryDirectory(dir=OUT) as work:
            for part, row in pairs:
                with TemporaryDirectory(dir=work) as tmp:
                    root = Path(tmp)
                    download = batch.bind(batch.download, FOLDER=root, CACHE=OUT/"chunks")
                    download(part, row)
                    path = root/Path(row["path"]).name
                    meta = json.loads(path.with_suffix(".db.json").read_bytes())
                    require(digest(path) == meta["sha256"], "Transport mismatch")
                    info = collect(path, acc, trace)
                    require(info["parent"] == drive, "Wrong drive")
                    databases.append(dict(info, sha256=meta["sha256"]))
            total = sum(d["scenes"] for d in databases)
            payload = arrays(acc, trace, *context, total)
            hashes = {}
            for name, values in payload.items():
                dest = Path(work)/(name+".npz")
                np.savez_compressed(dest, **values)
                hashes[name] = digest(dest)
            record = dict(parent=drive, lock=key, clips=len(acc["T"]), scenes=total,
                          databases=databases, hashes=hashes)
            (Path(work)/"record.json").write_text(json.dumps(record), encoding="utf8")
            Path(work).rename(folder)
    record = json.loads((folder/"record.json").read_bytes())
    require(record["parent"] == drive and record["lock"] == key and
            [d["database"] for d in record["databases"]] == [Path(r["path"]).name for _,r in pairs],
            "Checkpoint identity mismatch")
    for name in ("replay","signals","routes"):
        require(digest(folder/(name+".npz")) == record["hashes"][name], "Checkpoint drift")
    return record


def run(path):
    lock.run("public", path)
    key = sha(lock.LOCK)
    split = read(SPLIT)
    batch.retry(inv.scan)
    parts = read(lock.DIR)
    require(sha(lock.DIR) == read(lock.LOCK)["inventory_sha256"], "Directory drift")
    lock.validate(parts, split, read(lock.CHECK))
    layers = vegas.read_map(path)
    groups = read_groups(path)
    context = layers, groups, MapIndex.build(layers[0], groups)
    (OUT/"chunks").mkdir(parents=True, exist_ok=True)
    records, seen = [], {"S":set(), "T":set()}
    with batch.exclusive(OUT/"ingest.lock"):
        for drive in split["assignments"]["test"]:
            pairs = [(p,r) for p in parts for r in p["databases"] if inv.parent(r["path"]) == drive]
            pairs.sort(key=lambda pair: pair[1]["path"])
            record = drive_cache(drive, pairs, context, key)
            with np.load(OUT/drive/"replay.npz") as data:
                for field, prior in seen.items():
                    ids = set(data[field].tolist())
                    require(len(ids) == record["clips"] and not ids & prior, "Duplicate clip")
                    prior.update(ids)
            records.append(record)
            print("Verified drives", len(records), flush=True)
        require(sum(len(r["databases"]) for r in records) == split["inventory"]["test"]["databases"],
                "Database count drift")
        result = dict(lock=key, drives=records, clips=len(seen["T"]), scenes=sum(r["scenes"] for r in records))
        if MANIFEST.exists():
            require(json.loads(MANIFEST.read_bytes()) == result, "Ingest drift")
        else:
            with MANIFEST.open("x", encoding="utf8", newline="\n") as f:
                json.dump(result, f, indent=2, sort_keys=True)
                f.write("\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
