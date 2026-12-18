"""Read-only integration checks. No planner, learned weights or scoring."""
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from experiments.singapore_prepare import POSES
from experiments.prepare_boston import indices
from src.datasets.route import read_groups, route_ahead, match_lanes
from src.datasets.scene_context import MapIndex
from tools import round9_map as vegas
from tools.round9_integration import integration
from tools.round9_split import ROOT, SPLIT, read, require, sha, inv


def inspect_log(path, lines):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.execute("pragma query_only=on")
        db.execute("pragma trusted_schema=off")
        require(db.execute("select location, logfile from log").fetchall() == [("las_vegas", path.stem)],
                "Wrong city or log: "+path.name)
        db.execute("select track_token,x,y,yaw,length,width from lidar_box where lidar_pc_token=? limit 0", (b"",))
        db.execute("select t.token from track t join category g on t.category_token=g.token where g.name='vehicle' limit 0")
        scenes = defaultdict(list)
        poses = []
        for scene, token, t, x, y, w, a, b, c in db.execute(POSES):
            if scene:
                scenes[scene].append(len(poses))
            poses.append((t, x, y, np.arctan2(2*(w*c+a*b), 1-2*(b*b+c*c))))
        require(len(poses) == db.execute("select count(*) from lidar_pc").fetchone()[0] > 0, "Pose join")
        poses = np.asarray(poses)
        require(np.isfinite(poses).all() and np.all(np.diff(poses[:,0]) > 0), "Invalid timestamp or pose")
        anchors = []
        for frame_ids in scenes.values():
            ix = indices(poses[frame_ids,0].astype(np.int64))
            if ix is not None:
                anchors.append(frame_ids[ix[4]])
        signals = Counter()
        missing = 0
        for k, state, count in db.execute("select lane_connector_id,status,count(*) from traffic_light_status group by 1,2"):
            if k is None or -int(k) not in lines:
                missing += count
            signals[state or "unknown"] += count
        return poses, anchors, dict(scenes=len(scenes), frames=len(poses), anchors=len(anchors),
                                    signals=dict(signals), unmapped_signal_rows=missing)


def check(folder, map_path):
    split = read(SPLIT)
    for p, h in split["fingerprints"].items():
        require(sha(p) == h, "Input drift "+p)
    rows = integration(read("artifacts/v2/round9_directory.json"), split)
    require({p.name for p in folder.glob("*.db")} == {Path(r["path"]).name for _, r in rows}, "Unexpected or missing logs")
    with map_path.open("rb") as f:
        map_hash = hashlib.file_digest(f, "sha256").hexdigest()
    require(map_hash == read("results/round9_map_check.json")["sha256"], "Map drift")
    lines, _, _, graph = vegas.read_map(map_path)
    groups = read_groups(map_path)
    index = MapIndex.build(lines, groups)
    reports = []
    for drive in split["assignments"]["integration"]:
        chunks, stamps = [], []
        for part, row in rows:
            if inv.parent(row["path"]) != drive:
                continue
            path = folder/Path(row["path"]).name
            with path.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            record = dict(row, parent=drive, archive=part["part"], sha256=checksum, split=sha(SPLIT))
            require(record == json.loads(path.with_suffix(".db.json").read_bytes()), "Local drift")
            poses, anchors, info = inspect_log(path, lines)
            reports.append(dict(record, **info))
            chunks.append(poses)
            stamps.extend(poses[anchors,0])
        trace = np.concatenate(chunks)
        times, keep = np.unique(trace[:,0], return_index=True)
        xyz = trace[keep,1:]
        starts = np.searchsorted(times, stamps)
        gaps = np.where(np.diff(times) > 1e6)[0]+1
        stops = np.r_[gaps, len(times)][np.searchsorted(gaps, starts, side="right")]
        routes = [route_ahead(xyz[i:j], index, groups, lines, graph)[0] for i,j in zip(starts,stops)]
        matched = int(np.count_nonzero(match_lanes(xyz[starts], index)))
        print(drive, len(starts), matched, sum(map(bool, routes)), flush=True)
        yield dict(parent=drive, anchors=len(starts), lane_matches=matched, routes=sum(map(bool, routes)),
                   databases=[r for r in reports if r["parent"] == drive])


def run(map_path):
    records = list(check(ROOT/"artifacts/v2/vegas_int", map_path))
    target = ROOT/"results/round9_integration.json"
    result = dict(split=sha(SPLIT), map_record=sha("results/round9_map_check.json"), drives=records)
    if target.exists():
        require(json.loads(target.read_bytes()) == result, "Integration drift")
    else:
        with target.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
