from src.settings import OUT
import csv, sys, sqlite3, json
from pathlib import Path
import numpy as np
from contextlib import closing
from collections import defaultdict

out = OUT
root = Path(sys.argv[1])
folder = Path(sys.argv[2])
partition = sys.argv[3] if len(sys.argv) > 3 else "test"
if partition not in ("dev", "test"):
    raise ValueError("Expected dev or test")
with np.load(folder / "target.npz") as z:
    ids = {(l, t): str(k) for l, t, k in zip(z["log"], z["T"], z["lead"])}
logs = defaultdict(list)
for r in csv.DictReader((folder / f"{partition}_cases.csv").open()):
    if float(r["speed"]) < 0.5:
        logs[r["log"]].append(r)
records = []
for name, rs in logs.items():
    with closing(
        sqlite3.connect(
            (root / (name + ".db")).resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as c:
        scenes = defaultdict(list)
        for s, t, k, x, y, w, a, b, d in c.execute(
            "select l.scene_token,l.timestamp,l.token,e.x,e.y,e.qw,e.qx,e.qy,e.qz from lidar_pc l join ego_pose e on l.ego_pose_token=e.token order by l.timestamp"
        ):
            if s:
                scenes[s.hex()].append(
                    (
                        t,
                        k,
                        x,
                        y,
                        np.arctan2(2 * (w * d + a * b), 1 - 2 * (b * b + d * d)),
                    )
                )
        cars = {
            r[0]
            for r in c.execute(
                "select t.token from track t join category g on t.category_token=g.token where g.name='vehicle'"
            )
        }
        index = {}
        for s, rows in scenes.items():
            times = np.array([r[0] for r in rows])
            grid = np.arange(times[0], times[-1] + 1, 500000)
            j = np.searchsorted(times, grid)
            j -= abs(times[j - 1] - grid) < abs(times[j] - grid)
            seq = [rows[i] for i in j]
            for i, frame in enumerate(seq):
                index[frame[1].hex()] = (seq, i)
        cache = {}

        def boxes(token):
            if token not in cache:
                cache[token] = {
                    k.hex(): [x, y]
                    for k, x, y in c.execute(
                        "select track_token,x,y from lidar_box where lidar_pc_token=?",
                        (token,),
                    )
                    if k in cars
                }
            return cache[token]

        for r in rs:
            seq, i = index[r["frame"]]
            window = seq[i - 4 : i + 7]
            t = np.array([a[0] for a in window])
            xy = np.array([a[2:4] for a in window])
            ev = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 1e6 / np.diff(t)
            assert abs(ev[3] - float(r["speed"])) < 1e-6
            assert (
                abs(
                    np.linalg.norm(xy[5:] - xy[4], axis=1).max() - float(r["excursion"])
                )
                < 1e-6
            )
            track = []
            for _, token, x, y, a in window[:5]:
                u = np.array([np.cos(a), np.sin(a)])
                v = np.array([-u[1], u[0]])
                cand = []
                for k, pos in boxes(token).items():
                    rel = np.subtract(pos, [x, y])
                    px, py = rel @ u, rel @ v
                    if 0 < px < 40 and abs(py) < 2:
                        cand.append((px, py, k))
                track.append(min(cand)[2] if cand else "")
            k = track[-1]
            assert k == ids[name, r["frame"]]
            points = [boxes(w[1]).get(k) for w in window[:5]]
            r.update(
                time=int(t[4]),
                times=t.tolist(),
                ego_speed=ev.tolist(),
                history_ids=track,
                candidate=k,
                points=points,
                axis=u.tolist(),
            )
            records.append(r)
assert len(records) == {"test": 4377, "dev": 7141}[partition]
(out / ("trace.json" if partition == "test" else "dev_trace.json")).write_text(
    json.dumps(records)
)
