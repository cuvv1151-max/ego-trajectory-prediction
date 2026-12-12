"""Transfer the frozen nuScenes Top-K models to the original Mini external split."""

import sys, sqlite3, csv, math
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import numpy as np
from experiments.prepare_topk import tracks


def build(folder, db):
    with np.load(folder / "target.npz") as z:
        mask = z["partition"] == "external"
        X, Y, B, L, T, dec = [z[k][mask] for k in ("X", "Y", "B", "log", "T", "dec")]
    a = np.zeros((len(T), 5, 5, 5), np.float32)
    for log in sorted(set(L)):
        p = db / (log + ".db")
        with closing(sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)) as c:
            scenes = defaultdict(list)
            for s, t, k, x, y, w, qx, qy, qz in c.execute(
                "select l.scene_token,l.timestamp,l.token,e.x,e.y,e.qw,e.qx,e.qy,e.qz from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp"
            ):
                if s:
                    scenes[s].append(
                        (
                            t,
                            k,
                            [x, y],
                            math.atan2(
                                2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)
                            ),
                        )
                    )
            cars = {
                r[0]
                for r in c.execute(
                    "select t.token from track t join category g on t.category_token=g.token where g.name='vehicle'"
                )
            }
            hist, poses, objects = {}, {}, {}
            for rows in scenes.values():
                ts = np.array([r[0] for r in rows])
                grid = np.arange(ts[0], ts[-1] + 1, 500000)
                idx = np.searchsorted(ts, grid)
                idx -= abs(ts[idx - 1] - grid) < abs(ts[idx] - grid)
                ids = []
                for j in idx:
                    t, k, xy, yaw = rows[j]
                    token = k.hex()
                    ids.append(token)
                    poses[token] = xy, yaw, t
                    objects[token] = {
                        tr.hex(): [x, y]
                        for tr, x, y in c.execute(
                            "select track_token,x,y from lidar_box where lidar_pc_token=?",
                            (k,),
                        )
                        if tr in cars
                    }
                    if len(ids) >= 5:
                        hist[token] = ids[-5:]
            for i in np.where(L == log)[0]:
                ids = hist[T[i]]
                a[i] = tracks(ids, poses, objects)
                assert (
                    abs(
                        np.linalg.norm(
                            np.subtract(poses[ids[-2]][0], poses[ids[-1]][0])
                        )
                        - np.linalg.norm(X[i, 6:8])
                    )
                    < 1e-6
                )
    assert len(T) == 9258
    np.savez_compressed(
        "artifacts/topk_external.npz",
        A=a,
        X=X.astype("f"),
        Y=Y.astype("f"),
        B=B.astype("f"),
        dec=dec,
    )


def evaluate():
    import torch
    from experiments.train_topk import Forecast

    torch.set_num_threads(3)
    with np.load("artifacts/topk_external.npz") as z:
        a, x, y, b, dec = [torch.from_numpy(z[k]) for k in ("A", "X", "Y", "B", "dec")]
    low = x[:, 6:8].norm(dim=1) / x[:, 11] < 0.5
    ex = y.norm(dim=2).amax(1)
    groups = dict(
        all=ex >= 0,
        hold=low & (ex <= 0.5),
        start=low & (ex >= 2),
        creep=low & (ex > 0.5) & (ex < 2),
        decel=dec,
    )
    rows = []
    with torch.no_grad():
        for folder in sys.argv[2:]:
            for mode in ["single", "mean3", "mean5", "attention5"]:
                if not (Path(folder) / f"{mode}_17.pt").exists():
                    continue
                values = []
                for seed in [17, 37, 73]:
                    pack = torch.load(
                        Path(folder) / f"{mode}_{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    model = Forecast(mode)
                    model.load_state_dict(pack["state"])
                    model.eval()
                    data = (
                        torch.zeros_like(a)
                        if Path(folder).name == "no_neighbors"
                        else a
                    )
                    pred = (
                        b
                        + model((x - pack["mu"]) / pack["sd"], data).reshape(-1, 6, 2)
                        * pack["scale"]
                    )
                    err = (pred - y).norm(dim=2)
                    assert torch.isfinite(err).all()
                    for label, m in groups.items():
                        rows.append(
                            [
                                Path(folder).name,
                                mode,
                                seed,
                                label,
                                int(m.sum()),
                                float(err[m].mean()),
                                float(err[m, -1].mean()),
                            ]
                        )
                    values.append(
                        [
                            err.mean().item(),
                            err[:, -1].mean().item(),
                            err[dec].mean().item(),
                            err[groups["start"]].mean().item(),
                        ]
                    )
                print(folder, mode, np.mean(values, 0))
    with open("artifacts/transfer_topk.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("run model seed group windows ADE FDE".split())
        w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "evaluate":
        evaluate()
