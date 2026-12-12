"""Re-fit selector variants using the original scene split."""

import csv, sys
import numpy as np
from pathlib import Path
from src.datasets.nuscenes import load
from src.models.residual_mlp import train_residual
from src.settings import CFG, OUT
from src.evaluation.metrics import displacement

samples, poses, objects = load(Path(sys.argv[1]))
with np.load(OUT / "source.npz") as z:
    motion, Y, B, S, T, val, dec = [
        z[k] for k in ("X", "Y", "B", "S", "T", "val", "dec")
    ]
X = np.column_stack((motion[:, :17], np.zeros(len(S))))
filtered = X.copy()
changes = []
for records in samples.values():
    ids = [s for _, s in sorted(records)]
    changes.append(dict(zip(ids[2:], ids[:-2])))
older = {k: v for scene in changes for k, v in scene.items()}
previous = {
    b: a
    for records in samples.values()
    for a, b in zip(
        [s for _, s in sorted(records)], [s for _, s in sorted(records)][1:]
    )
}
events = []
direction = np.zeros((len(X), 2))
for i, s in enumerate(T):
    if not X[i, 12]:
        continue
    p = previous[s]
    o = older[s]
    ego, angle, t = poses[s]
    ego_prev, _, tp = poses[p]
    _, _, to = poses[o]
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    eligible = []
    for key, point in objects[s].items():
        x, y = np.subtract(point, ego) @ rot
        if 0 < x < 40 and abs(y) < 2:
            xy_old = objects[o].get(key)
            velocity = (
                None
                if xy_old is None
                else np.subtract(point, xy_old) @ rot / ((t - to) / 1e6)
            )
            opposed = (
                velocity is not None
                and np.linalg.norm(velocity) >= 1
                and velocity[0] / np.linalg.norm(velocity) < -0.5
            )
            eligible.append((x, y, key, opposed, velocity))
    original = min(eligible)
    velocity = original[4]
    if velocity is not None and np.linalg.norm(velocity) >= 1:
        direction[i] = [1, velocity[0] / np.linalg.norm(velocity)]
    if not original[3]:
        continue
    alternative = min((c for c in eligible if not c[3]), default=None)
    filtered[i, 12:] = 0
    if alternative:
        x, y, key, _, _ = alternative
        filtered[i, 12:15] = [1, x, y]
        old = objects[p].get(key)
        if old is not None:
            dt = (t - tp) / 1e6
            filtered[i, 15:] = [
                1,
                *(
                    (np.subtract(objects[s][key], old) - np.subtract(ego, ego_prev))
                    @ rot
                    / dt
                ),
            ]
    events.append(
        (s, S[i], bool(val[i]), original[2], alternative[2] if alternative else "")
    )

changed = np.isin(T[val], [e[0] for e in events if e[2]])
variants = {
    "original": X[:, :17],
    "filtered": filtered[:, :17],
    "motion": motion,
    "motion_direction": np.column_stack((motion, direction)),
}
delta = []
with (OUT / "direction.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "model", "slice", "windows", "ADE_m", "FDE_m"])
    for seed in CFG["seeds"]:
        for model, x in variants.items():
            pred = train_residual(x, B, seed, ~val, Y)
            e = displacement(pred[val], Y[val])
            if model == "original":
                base = e.mean(1)
            if model == "filtered":
                delta.append((e.mean(1) - base)[changed])
            for name, m in [
                ("all", np.ones(val.sum(), bool)),
                ("changed", changed),
                ("lead_deceleration", dec[val]),
            ]:
                w.writerow([seed, model, name, m.sum(), e[m].mean(), e[m, -1].mean()])
print("Changed", changed.sum(), "Improved", (np.mean(delta, axis=0) < 0).sum())
