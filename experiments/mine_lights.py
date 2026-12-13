"""Extract same-tick connector observations only on the 88 remaining train drives."""
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
import sys
import zipfile

import numpy as np
from experiments.train_joint import OUT, verified
from src.features.signals import COLORS


def remaining():
    verified()
    plan = json.loads((OUT / "split.json").read_text())
    with np.load(OUT / "ppo_train.npz") as d:
        used = set(d["parent"])
    train = {k for k, v in plan.items() if v == "train"}
    assert len(used) == 24 and used <= train and len(train) == 112
    return sorted(train - used)


def extract(archive, shard):
    assert shard in (0, 1)
    selected = set(remaining()[shard::2])
    with np.load(OUT / "train.npz") as d:
        tokens, parents = d["T"], d["parent"]
    ids = np.flatnonzero(np.isin(parents, list(selected)))
    anchor = {bytes.fromhex(tokens[i]):i for i in ids}
    assert len(anchor) == len(ids)
    times, lights = {}, []
    with zipfile.ZipFile(archive) as z:
        members = sorted(k for k in z.namelist() if k.endswith(".db") and
                         re.sub(r"_\d+_\d+$", "", Path(k).stem) in selected)
        for j, member in enumerate(members):
            parent = re.sub(r"_\d+_\d+$", "", Path(member).stem)
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(z.read(member))
                db.execute("pragma query_only=ON")
                for token, ts in db.execute("select token,timestamp from lidar_pc"):
                    if token in anchor:
                        i = anchor[token]
                        assert i not in times and parents[i] == parent
                        times[i] = ts
                for k, c, status in db.execute(
                        "select lidar_pc_token,lane_connector_id,status from traffic_light_status"):
                    if k in anchor and c is not None:
                        lights.append((anchor[k], c, COLORS.get(status, 0)))
            if j % 80 == 0:
                print(shard, j, len(members), len(times), flush=True)
    assert set(times) == set(ids)
    print(shard, len(members), len(times), len(lights), flush=True)
    np.savez(OUT / f"mined_lights_{shard}.npz", idx=ids, T=tokens[ids],
             ts=[times[i] for i in ids], lights=np.array(lights, dtype=np.int64))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), int(sys.argv[2]))
