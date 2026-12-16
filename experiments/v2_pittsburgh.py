"""Pittsburgh training parts for v2 (docs/v2_dev.md, P2).

    python -m experiments.v2_pittsburgh PART ARCHIVE

PART is pit0 to pit3; ARCHIVE is nuplan-v1.1_train_pittsburgh.zip. The parts hold the 112 drives
that v1 assigned to Pittsburgh training (artifacts/joint/split.json, checked against
artifacts/pittsburgh_split.json). None of them was a v1 development, test or holdout drive, and
Pittsburgh is never a development or test city in v2. The drives are ordered by a fixed hash and
cut into four parts of 28. Clips are cut exactly as for the Boston training parts
(experiments/prepare_boston.py): every scene with four 0.5 s history frames and 6 s at 10 Hz.

Writes artifacts/v2/pittsburgh/PART/{plan.json, replay.npz, signals.npz} in the format of the
Boston training parts, and results/v2_pittsburgh_PART.json. A finished part is not rebuilt, and
a changed drive list is refused.
"""
import hashlib
import json
import sqlite3
import sys
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.prepare_boston import indices, parent
from experiments.prepare_signals import FRAMES

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO/"artifacts"/"v2"/"pittsburgh"
PARTS = tuple(f"pit{i}" for i in range(4))
LOCATION = "us-pa-pittsburgh-hazelwood"
DRIVES_PER_PART = 28


def v1_training_drives(artifacts=REPO/"artifacts"):
    """The drives v1 trained on in Pittsburgh, after checking v1's two split files agree."""
    from experiments.prepare_joint import assign
    groups = json.loads((artifacts/"pittsburgh_split.json").read_text())["groups"]
    plan = json.loads((artifacts/"joint"/"split.json").read_text())
    if assign(groups) != plan:
        raise SystemExit("artifacts/joint/split.json does not match artifacts/pittsburgh_split.json")
    return sorted(d for d, part in plan.items() if part == "train")


def assign_parts(drives):
    order = sorted(drives, key=lambda d: hashlib.sha256(("v2-pittsburgh:" + d).encode()).digest())
    if len(order) != len(PARTS)*DRIVES_PER_PART:
        raise SystemExit(f"Expected {len(PARTS)*DRIVES_PER_PART} Pittsburgh training drives, found {len(order)}")
    return {part: order[i*DRIVES_PER_PART:(i + 1)*DRIVES_PER_PART] for i, part in enumerate(PARTS)}


def read_log(db, drive, clips):
    """Append every eligible scene of one log to clips; returns the number of scenes seen.

    The same queries and the same frame rule as the Boston parts (experiments/prepare_boston.py).
    """
    assert db.execute("select location from log").fetchone()[0] == LOCATION
    records = {}
    for s, k, t, *row in db.execute(
            "select l.scene_token,l.token,l.timestamp,e.x,e.y,e.qw,e.qx,e.qy,e.qz "
            "from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp"):
        if s:
            records.setdefault(s, []).append((k, t, row))
    cars = {k: i + 1 for i, (k,) in enumerate(db.execute(
        "select t.token from track t join category g on t.category_token=g.token "
        "where g.name='vehicle' order by t.token"))}
    need = {}
    for s, rows in records.items():
        ts = np.array([r[1] for r in rows])
        ids = indices(ts)
        if ids is None:
            continue
        i = len(clips["poses"])
        x, y, w, qx, qy, qz = np.array([rows[k][2] for k in ids]).T
        yaw = np.arctan2(2*(w*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
        clips["poses"].append(np.column_stack([x, y, yaw]))
        clips["times"].append((ts[ids] - ts[ids[4]])/1e6)
        clips["tokens"].append(rows[ids[4]][0].hex())
        clips["scenes"].append(s.hex())
        clips["drives"].append(drive)
        for h, k in enumerate(ids[FRAMES]):
            need[rows[k][0]] = (i, h)
        for k in ids:
            for tr, *box in db.execute(
                    "select track_token,x,y,yaw,length,width from lidar_box where lidar_pc_token=?",
                    (rows[k][0],)):
                if tr in cars:
                    clips["boxes"].append([cars[tr], *box])
            clips["offsets"].append(len(clips["boxes"]))
    for k, c, state in db.execute("select lidar_pc_token,lane_connector_id,status from traffic_light_status"):
        if k in need and c is not None:
            clips["signals"].append((*need[k], c, state or "unknown"))
    return len(records)


def prepare(part, archive, artifacts=REPO/"artifacts", root=ROOT, results=REPO/"results"):
    if part not in PARTS:
        raise SystemExit(f"PART must be one of {', '.join(PARTS)}")
    folder = root/part
    if (folder/"replay.npz").exists() and (folder/"signals.npz").exists():
        print(part, "already prepared", flush=True)
        return
    chosen = assign_parts(v1_training_drives(artifacts))[part]
    clips = {k: [] for k in ("poses", "times", "tokens", "scenes", "drives", "boxes", "signals")}
    clips["offsets"] = [0]
    total = 0
    with zipfile.ZipFile(archive) as z:
        names = sorted(k for k in z.namelist() if k.endswith(".db"))
        files = [k for k in names if parent(k) in chosen]
        missing = set(chosen) - {parent(k) for k in files}
        if missing:
            raise SystemExit(f"{len(missing)} drives of {part} are not in {archive}")
        plan = dict(part=part, drives=chosen, databases=len(files), archive_drives=len({parent(k) for k in names}),
                    rule="v1 Pittsburgh training drives ordered by sha256('v2-pittsburgh:' + drive), 28 per part")
        folder.mkdir(parents=True, exist_ok=True)
        lock = folder/"plan.json"
        if lock.exists() and json.loads(lock.read_text()) != plan:
            raise SystemExit(f"{lock} lists other drives")
        lock.write_text(json.dumps(plan, sort_keys=True, indent=2))
        print(part, len(chosen), "drives,", len(files), "databases", flush=True)
        for j, name in enumerate(files):
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(z.read(name))
                db.execute("pragma query_only=ON")
                total += read_log(db, parent(name), clips)
            if j % 25 == 0:
                print(part, j, "of", len(files), "databases,", len(clips["poses"]), "clips", flush=True)
    tokens, scenes = clips["tokens"], clips["scenes"]
    assert len(set(scenes)) == len(set(tokens)) == len(tokens) and set(clips["drives"]) == set(chosen)
    for file in (artifacts/"joint"/"dev.npz", artifacts/"joint"/"test.npz", artifacts/"pittsburgh.npz"):
        with np.load(file) as old:
            assert set(scenes).isdisjoint(old["S"]) and set(tokens).isdisjoint(old["T"]), file
    boxes = np.asarray(clips["boxes"])
    assert np.isfinite(boxes).all() and (boxes[:, 4:] > 0).all()
    times = np.array(clips["times"])
    episode, frame, connector, status = zip(*clips["signals"])
    np.savez(folder/"signals.npz", T=tokens, times=times[:, FRAMES], episode=episode, frame=frame,
             connector=connector, status=status)
    np.savez(folder/"replay.npz", idx=np.arange(len(tokens)), T=tokens, S=scenes, parent=clips["drives"],
             boxes=boxes, offsets=clips["offsets"], poses=clips["poses"], times=times, total=total)
    per_drive = np.unique(clips["drives"], return_counts=True)[1]
    record = dict(part=part, drives=len(chosen), databases=len(files), scenes=total, clips=len(tokens),
                  clips_per_drive=dict(min=int(per_drive.min()), median=float(np.median(per_drive)),
                                       max=int(per_drive.max())),
                  boxes=int(len(boxes)), signal_rows=len(episode),
                  signal_status={s: int(c) for s, c in zip(*np.unique(status, return_counts=True))})
    out = results/f"v2_pittsburgh_{part}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


def load(part, root=ROOT):
    with np.load(root/part/"replay.npz") as z:
        d = dict(z)
    plan = json.loads((root/part/"plan.json").read_text())
    assert plan["part"] == part and set(d["parent"]) == set(plan["drives"])
    return d


if __name__ == "__main__":
    prepare(sys.argv[1], Path(sys.argv[2]))
