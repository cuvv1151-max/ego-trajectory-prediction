"""Create a minimal numeric cache for GPU training after experiments.train."""

from pathlib import Path
import sys
import numpy as np
from src.datasets.nuscenes import load


def tracks(ids, poses, objects):
    """Nearest five vehicles within 40 m at t0. Never substitute a different track."""
    assert len(ids) == 5
    ego, yaw, _ = poses[ids[-1]]
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    ego = np.asarray(ego)
    candidates = sorted(
        (np.linalg.norm(pos - ego), k) for k, pos in objects[ids[-1]].items()
    )
    a = np.zeros((5, 5, 5), np.float32)
    for j, (dist, k) in enumerate(candidates[:5]):
        if dist > 40:
            break
        for h, f in enumerate(ids):
            pt = objects[f].get(k)
            if pt is None:
                continue
            a[j, h, :2] = (pt - ego) @ rot / 40
            a[j, h, 2:4] = (np.asarray(pt) - poses[f][0]) @ rot / 40
            a[j, h, 4] = 1
    return a


if __name__ == "__main__":
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("artifacts")
    with np.load(folder / "source.npz") as z:
        X, Y, B, S, T, val, dec = [
            z[k] for k in ("X", "Y", "B", "S", "T", "val", "dec")
        ]
    samples, poses, objects = load(Path(sys.argv[1]))
    history = {}
    for scene, records in samples.items():
        ids = [k for _, k in sorted(records)]
        for i in range(4, len(ids)):
            history[ids[i]] = ids[i - 4 : i + 1]
    A = np.stack([tracks(history[k], poses, objects) for k in T])
    assert not set(S[val]) & set(S[~val])
    assert val.sum() == 5088 and (~val).sum() == 20468
    assert np.isfinite(A).all()
    dest = Path("artifacts/topk.npz")
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        dest,
        X=X.astype("f"),
        A=A,
        Y=Y.astype("f"),
        B=B.astype("f"),
        val=val,
        dec=dec,
        scene=np.unique(S, return_inverse=True)[1],
    )
    print(
        dest,
        dest.stat().st_size,
        "bytes",
        A.shape,
        "valid counts",
        np.bincount(A[:, :, -1, 4].sum(1).astype(int)),
    )
