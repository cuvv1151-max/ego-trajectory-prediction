"""Audit prior nuPlan use and lock the Singapore protocol without reading new outcomes."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import zipfile

import numpy as np
import yaml

from experiments.prepare_boston import parent
from experiments.multicity_split import ROOT, OUT, TRAIN, TEST, digest, split
from experiments.holdout import LOCK, manifest
from src.features.hdmap import read_map, map_zone, match

CONFIG = Path("configs/singapore.yaml")
PUBLIC = Path("results/singapore_freeze.json")
LOCAL = OUT / "singapore"
KEYS = ("parent", "S", "T")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked(path, value, create):
    if path.exists():
        require(json.loads(path.read_text()) == value, f"Frozen content changed: {path}")
    elif create:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(encode(value))
    else:
        raise ValueError(f"Missing lock: {path}")


def choose(names, excluded, cfg):
    require(len(names) == len({Path(n).stem for n in names}), "Duplicate database")
    fresh = set(map(parent, names)) - excluded
    n = cfg["test_drives"]
    require(len(fresh) >= n, "Insufficient independent drives")
    ranked = sorted(fresh, key=lambda p: sha((cfg["selection_salt"] + ":" + p).encode()))
    return ranked[:n], ranked[n:]


def add_partition(seen, data):
    ids = {k: set(data[k]) for k in KEYS}
    for k in KEYS:
        require(ids[k] and not ids[k].intersection(seen[k]), f"Empty or overlapping {k}")
    for k in KEYS:
        seen[k].update(ids[k])
    return {k: len(ids[k]) for k in KEYS}


def inventory(original):
    seen = {k: set() for k in KEYS}
    rows = {}
    files = {"mini": original/"target.npz", "pittsburgh_external": OUT.parent/"pittsburgh.npz",
             "boston_previous": OUT/"boston/replay.npz"}
    files.update({"pittsburgh_"+p: OUT/(p+".npz") for p in ("train", "dev", "test")})
    files.update({"boston_"+p: ROOT/p/"replay.npz" for p in (*TRAIN, "dev", *TEST)})
    plan = split()
    joint = json.loads((OUT/"split.json").read_text())
    for name, path in files.items():
        with np.load(path) as z:
            rows[name] = add_partition(seen, z)
            city, part = name.split("_", 1) if "_" in name else (name, "")
            if city == "boston" and part != "previous":
                require(set(z["parent"]) == set(plan[part]), name)
            if city == "pittsburgh" and part != "external":
                require(set(z["parent"]) == {k for k, v in joint.items() if v == part}, name)
    return seen, rows


def mini_audit(original, mini, cfg, layers, seen):
    first = json.loads((original/"nuplan_split.json").read_text())
    later = json.loads((original/"gate_split.json").read_text())
    files = sorted(mini.glob("*.db"))
    require(len(files) == 64 and {f.stem for f in files} == set(first) == set(later), "Mini inventory")
    counts = Counter()
    poses = []
    drives = {}
    with np.load(original/"target.npz") as z:
        logs = z["log"]
        require(set(logs) == set(first), "Mini cache logs")
        cached = {k:z[k] for k in ("parent","city","partition")}
    for f in files:
        with closing(sqlite3.connect(f.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            city, name = db.execute("select location, logfile from log").fetchone()
            require(f.stem == name, "Database filename mismatch")
            p = parent(f)
            a, b = first[name], later[name]
            mask = logs == name
            require(all((v[mask] == a[k]).all() for k,v in cached.items()), "Mini cache split")
            require(a["city"] == b["city"] == city and a["parent"] == b["parent"] == p, name)
            if city != cfg["city"]:
                continue
            stage = b["partition"]
            require(stage in ("dev","test","external") and drives.setdefault(p, stage) == stage, name)
            counts[stage,"db"] += 1
            counts[stage,"windows"] += int(mask.sum())
            # Also exclude unwindowed Mini scene and lidar tokens.
            for key, table in (("S","scene"),("T","lidar_pc")):
                seen[key].update(r[0].hex() for r in db.execute("select token from "+table))
            poses.extend(db.execute("select e.x,e.y,e.qw,e.qx,e.qy,e.qz from lidar_pc l "
                                    "join ego_pose e on e.token=l.ego_pose_token order by l.timestamp").fetchall()[::20])
    xy = np.array(poses)
    w,x,y,z = xy[:,2:].T
    yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    road, _, _, _ = match(xy[:,:2], yaw, *layers[:3])
    require(np.any(road), "Map does not match any Mini pose")
    stages = {stage: dict(db=counts[stage,"db"], windows=counts[stage,"windows"],
                          parents=list(drives.values()).count(stage)) for stage in sorted(set(drives.values()))}
    return dict(partitions=stages, sampled_poses=len(road), matched=int((road!=0).sum()))


def freeze(args):
    cfg = yaml.safe_load(CONFIG.read_text())
    require(manifest() == json.loads(LOCK.read_text()), "Upstream model drift")
    with closing(sqlite3.connect(args.map.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        require(32600+map_zone(db) == cfg["map_epsg"], "Wrong region")
    layers = read_map(args.map)
    seen, rows = inventory(args.original)
    audit = mini_audit(args.original, args.mini, cfg, layers, seen)
    exclusions = {k:sorted(v) for k,v in seen.items()}
    model = ROOT/"neighbors"
    paths = [model/"h55_gate.npz"]
    with np.load(paths[0]) as gate:
        require(gate["split"].item() == digest(), "Gate split")
        require(set(gate["drives"]) == set().union(*(split()[p] for p in TRAIN)), "Gate training drives")
        threshold = float(gate["leadcut"][cfg["gate_level"]])
    for s in cfg["seeds"]:
        paths.extend(OUT/f"{n}_{s}.pt" for n in ("mixed","hdmap_geometry","one","multi","student"))
        paths.extend(model/f"{n}_{s}.pt" for n in ("h5_fusion","h54_linear","h57","h58_hard"))
    code = [Path(f) for f in ("experiments/history59.py","experiments/history55.py",
            "experiments/history5.py","experiments/prepare_boston.py","experiments/train_distill.py",
            "experiments/evaluate_temporal.py","src/evaluation/replay.py","src/simulation/replay.py",
            "src/models/start.py","src/models/start_gate.py","src/models/bicycle.py",
            "src/features/start.py","src/features/hdmap.py","src/features/observations.py",
            "experiments/singapore_freeze.py")]
    record = dict(protocol=cfg, mini=audit, prior=rows, excluded={k:len(v) for k,v in seen.items()},
                  exclusion_sha256=sha(encode(exclusions).encode()), split=digest(),
                  map_sha256=file_hash(args.map), lead_threshold=threshold,
                  files={p.relative_to(OUT).as_posix():file_hash(p) for p in paths},
                  code={p.as_posix():sha(p.read_text(encoding="utf8").encode()) for p in code})
    locked(PUBLIC, record, args.create)
    # Rebuild local IDs only after the public fingerprint matches.
    locked(LOCAL/"exclude.json", exclusions, True)
    print(audit, record["excluded"], len(paths), "model files", threshold, flush=True)
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            names = sorted(n for n in z.namelist() if n.endswith(".db"))
        chosen, reserve = choose(names, seen["parent"], cfg)
        selection = dict(chosen=chosen, reserve=reserve, inventory=sha(encode(names).encode()),
                         freeze=sha(encode(record).encode()))
        locked(LOCAL/"selection.json", selection, True)
        print("Selected",len(chosen),"reserved",len(reserve),"prior excluded",
              len(set(map(parent,names)) & seen["parent"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original","mini","map"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--create", action="store_true", help="Create the first lock, never overwrite")
    p.add_argument("--archive", type=Path, help="Optional Singapore train ZIP, inventory only")
    freeze(p.parse_args())
