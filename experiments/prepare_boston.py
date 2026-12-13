"""Lock a drive sample before reading any Boston outcomes."""
import hashlib
import json
from contextlib import closing
from pathlib import Path
import re
import sqlite3
import sys
import zipfile
import numpy as np
from experiments.prepare_signals import FRAMES
from experiments.holdout import LOCK, OUT, manifest

ROOT = OUT / "boston"


def parent(name):
    return re.sub(r"_\d+_\d+$", "", Path(name).stem)


def select(names, excluded, n=32):
    candidates = set(map(parent, names)) - excluded
    if len(candidates) < n:
        raise ValueError("Insufficient eligible drives")
    return sorted(candidates, key=lambda s:hashlib.sha256(("boston-v1:"+s).encode()).digest())[:n]


def indices(ts):
    grid = np.arange(ts[0], ts[-1]+1, 500000)
    idx = np.searchsorted(ts, grid)
    idx -= abs(ts[idx-1]-grid) < abs(ts[idx]-grid)
    for h in range(4, len(idx)-6):
        dt = np.diff(ts[idx[h-4:h+7]])
        if dt.min() < 350000 or dt.max() > 650000:
            continue
        ticks = ts[idx[h]] + np.arange(61)*100000
        future = np.searchsorted(ts, ticks, side="right") - 1
        if (ticks-ts[future]).max() > 90000:
            return None
        return np.r_[idx[h-4:h], future]
    return None


def prepare(archive, mini, root=ROOT, selection=None):
    root.mkdir(parents=True,exist_ok=True)
    assert manifest() == json.loads(LOCK.read_text())
    excluded = {parent(p) for p in mini.rglob("*.db")}
    if not excluded:
        raise ValueError("Expected extracted Mini logs")
    prior = set(json.loads((OUT.parent / "pittsburgh_split.json").read_text())["groups"])
    poses, times, boxes, signals, tokens, scenes, drives = [], [], [], [], [], [], []
    offsets = [0]
    total = 0
    with zipfile.ZipFile(archive) as z:
        names = sorted(k for k in z.namelist() if k.endswith(".db"))
        parents = set(map(parent, names))
        chosen = select(names, excluded | prior) if selection is None else selection
        assert set(chosen) <= parents - excluded - prior
        files = [k for k in names if parent(k) in chosen]
        plan = dict(drives=chosen, databases=len(files), total=len(parents),
                    excluded=len(parents & (excluded | prior)), freeze=json.loads(LOCK.read_text()))
        lock = root / "plan.json"
        if lock.exists() and json.loads(lock.read_text()) != plan:
            raise ValueError("Selection changed")
        lock.write_text(json.dumps(plan, sort_keys=True, indent=2))
        print(len(files), "databases", plan["excluded"], "excluded drives", flush=True)
        for j, name in enumerate(files):
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(z.read(name))
                db.execute("pragma query_only=ON")
                assert db.execute("select location from log").fetchone()[0] == "us-ma-boston"
                records = {}
                for s,k,t,*row in db.execute(
                        "select l.scene_token,l.token,l.timestamp,e.x,e.y,e.qw,e.qx,e.qy,e.qz "
                        "from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp"):
                    if s:
                        records.setdefault(s, []).append((k,t,row))
                cars = {k:i+1 for i,(k,) in enumerate(db.execute(
                    "select t.token from track t join category g on t.category_token=g.token "
                    "where g.name='vehicle' order by t.token"))}
                need = {}
                for s, rows in records.items():
                    total += 1
                    ts = np.array([r[1] for r in rows])
                    ids = indices(ts)
                    if ids is None:
                        continue
                    i = len(poses)
                    x,y,w,qx,qy,qz = np.array([rows[k][2] for k in ids]).T
                    yaw = np.arctan2(2*(w*qz+qx*qy),1-2*(qy*qy+qz*qz))
                    poses.append(np.column_stack([x,y,yaw]))
                    times.append((ts[ids]-ts[ids[4]])/1e6)
                    tokens.append(rows[ids[4]][0].hex())
                    scenes.append(s.hex())
                    drives.append(parent(name))
                    for h,k in enumerate(ids[FRAMES]):
                        need[rows[k][0]] = (i,h)
                    for k in ids:
                        for tr,*box in db.execute(
                                "select track_token,x,y,yaw,length,width from lidar_box where lidar_pc_token=?",
                                (rows[k][0],)):
                            if tr in cars:
                                boxes.append([cars[tr],*box])
                        offsets.append(len(boxes))
                for k,c,state in db.execute("select lidar_pc_token,lane_connector_id,status from traffic_light_status"):
                    if k in need and c is not None:
                        signals.append((*need[k],c,state or "unknown"))
            if j % 50 == 0:
                print(j, len(poses), flush=True)
    assert len(set(scenes)) == len(set(tokens)) == len(poses) and set(drives) == set(chosen)
    for file in [OUT / (k+".npz") for k in ("train","dev","test")] + [OUT.parent / "pittsburgh.npz"]:
        with np.load(file) as old:
            assert set(tokens).isdisjoint(old["T"]) and set(scenes).isdisjoint(old["S"])
    boxes = np.asarray(boxes)
    assert np.isfinite(boxes).all() and (boxes[:,4:]>0).all()
    ep,h,c,state = zip(*signals)
    np.savez(root/"signals.npz", T=tokens, times=np.array(times)[:,FRAMES],
             episode=ep, frame=h, connector=c, status=state)
    np.savez(root/"replay.npz", idx=np.arange(len(tokens)), T=tokens, S=scenes, parent=drives,
             boxes=boxes, offsets=offsets, poses=poses, times=times, total=total)
    print(total, len(poses), len(signals), flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
