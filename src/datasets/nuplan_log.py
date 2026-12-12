"""Shared 2 Hz resampling for Mini and held-out logs."""
import math
from collections import defaultdict
import numpy as np
from src.features.motion import features


def extract(c, track_fn=None):
    samples = defaultdict(list)
    poses = {}
    objects = defaultdict(dict)
    rows = defaultdict(list)
    for s, t, k, x, y, w, qx, qy, qz in c.execute(
        "select l.scene_token,l.timestamp,l.token,e.x,e.y,e.qw,e.qx,e.qy,e.qz from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp"
    ):
        if s:
            rows[s.hex()].append(
                (
                    t,
                    k,
                    [x, y],
                    math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)),
                )
            )
    cars = {
        r[0]
        for r in c.execute(
            "select t.token from track t join category g on t.category_token=g.token where g.name='vehicle'"
        )
    }
    for scene, a in rows.items():
        ts = np.array([r[0] for r in a])
        grid = np.arange(ts[0], ts[-1] + 1, 500000)
        idx = np.searchsorted(ts, grid)
        idx -= abs(ts[idx - 1] - grid) < abs(ts[idx] - grid)
        for j in idx:
            t, k, xy, yaw = a[j]
            key = k.hex()
            samples[scene].append((t, key))
            poses[key] = (xy, yaw, t)
            for tr, x, y in c.execute(
                "select track_token,x,y from lidar_box where lidar_pc_token=?", (k,)
            ):
                if tr in cars:
                    objects[key][tr.hex()] = [x, y]
    data = features(samples, poses, objects)
    if track_fn is not None:
        history = {}
        for records in samples.values():
            ids = [k for _, k in sorted(records)]
            history.update({ids[j]: ids[j-4:j+1] for j in range(4, len(ids))})
        data["A"] = np.stack([track_fn(history[k], poses, objects) for k in data["T"]])
    return data
