"""Join replay timestamps to recorded traffic light states without forward filling."""
from contextlib import closing, nullcontext
from pathlib import Path
import re
import sqlite3
import sys
import zipfile
import numpy as np

ROOT = Path("artifacts/joint")
FRAMES = list(range(5)) + list(range(9, 60, 5))


def extract(archive, part):
    file = {"train":"ppo_train", "dev":"replay", "test":"ppo_test"}[part]
    with np.load(ROOT / (file + ".npz")) as cache:
        tokens, parents, times = cache["T"], cache["parent"], cache["times"][:, FRAMES]
    anchors = {bytes.fromhex(t):i for i, t in enumerate(tokens)}
    assert len(anchors) == len(tokens)
    selected = set(parents)
    matched = set()
    rows = []
    local = archive.is_dir()
    with (nullcontext(None) if local else zipfile.ZipFile(archive)) as z:
        names = (p.name for p in archive.glob("*.db")) if local else z.namelist()
        files = sorted(k for k in names if k.endswith(".db") and
                       re.sub(r"_\d+_\d+$", "", Path(k).stem) in selected)
        for j, member in enumerate(files):
            parent = re.sub(r"_\d+_\d+$", "", Path(member).stem)
            uri = (archive / member).resolve().as_uri() + "?mode=ro&immutable=1" if local else ":memory:"
            with closing(sqlite3.connect(uri, uri=local)) as db:
                if not local:
                    db.deserialize(z.read(member))
                db.execute("pragma query_only=ON")
                frames = {(s,t):k for k,s,t in db.execute(
                    "select token,scene_token,timestamp from lidar_pc where scene_token is not null")}
                need = {}
                for (scene, t), k in frames.items():
                    if k not in anchors:
                        continue
                    i = anchors[k]
                    assert parent == parents[i] and i not in matched
                    matched.add(i)
                    for h, dt in enumerate(times[i]):
                        key = frames[scene, t + round(dt * 1e6)]
                        assert key not in need
                        need[key] = (i, h)
                for k, conn, state in db.execute(
                        "select lidar_pc_token,lane_connector_id,status from traffic_light_status"):
                    if k in need and conn is not None:
                        rows.append((*need[k], conn, state or "unknown"))
            if j % 50 == 0:
                print(part, j, len(files), len(matched), len(rows), flush=True)
    assert len(matched) == len(anchors)
    i, h, conn, state = zip(*rows)
    print(part, len(matched), np.unique(state, return_counts=True))
    np.savez(ROOT / f"signals_{part}.npz", T=tokens, times=times, episode=i, frame=h,
             connector=conn, status=state)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), sys.argv[2])
