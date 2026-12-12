"""Run after low_speed_gate dev/test and extract_lead dev/test. See docs/learned_gate.md."""

import json, csv, sys, hashlib
from pathlib import Path
import numpy as np
from src.settings import OUT, CFG
from src.models.learned_gate import inputs, fit, risk, weight

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
mode = sys.argv[2] if len(sys.argv) > 2 else "dev"
assert mode in ("dev", "test")
split = json.loads((folder / "gate_split.json").read_text())
with np.load(folder / "target.npz") as z:
    mask = np.array([split[l]["partition"] == mode for l in z["log"]])
    X, Y, B, G, L, T, dec = [
        z[k][mask] for k in ("X", "Y", "B", "parent", "log", "T", "dec")
    ]
assert len(set(G)) == ({"dev": 28, "test": 13}[mode])
assert not set(G) & {r["parent"] for r in split.values() if r["partition"] != mode}
speed = (
    np.linalg.norm(
        np.diff(
            np.column_stack([X[:, :8], np.zeros((len(X), 2))]).reshape(-1, 5, 2), axis=1
        ),
        axis=2,
    )
    / X[:, 8:12]
)
low = speed[:, -1] < 0.5
traces = json.loads(
    (OUT / ("dev_trace.json" if mode == "dev" else "trace.json")).read_text()
)
byid = {(r["log"], r["frame"]): r for r in traces}
rows = [byid[l, t] for l, t in zip(L[low], T[low])]
assert len(rows) == len(byid) == len(traces)
np.testing.assert_allclose(speed[low], [r["ego_speed"][:4] for r in rows], atol=1e-6)
exc = np.linalg.norm(Y, axis=2).max(1)
groups = dict(
    all=np.ones(len(X), bool),
    low=low,
    hold=low & (exc <= 0.5),
    creep=low & (exc > 0.5) & (exc < 2),
    start=low & (exc >= 2),
    moving=~low,
    decel=dec,
)
res = []
for seed in CFG["seeds"]:
    with np.load(folder / f"motion_{seed}.npz") as w:
        x = (X - w["mean"]) / np.maximum(w["std"], 0.01)
        res.append(
            ((np.tanh(x @ w["w"] + w["b"]) @ w["u"] + w["c"]) * w["scale"]).reshape(
                -1, 6, 2
            )
        )
res = np.array(res)


def errors(w):
    e = np.linalg.norm(B - Y + w[:, None, None] * res, axis=-1)
    return np.column_stack([e.mean((0, 2)), e[:, :, -1].mean(0)])


baseline = errors(np.ones(len(X)))
quiet = weight(speed, np.zeros(len(X)), 0.2, 1)
rule = quiet.copy()
pred = {"Motion": baseline, "Quiet": errors(quiet)}
choices = {}
for variant in ["ego", "interaction"]:
    x = np.stack(
        [
            inputs(
                r["ego_speed"][:4],
                r["points"],
                r["times"][:5],
                r["axis"],
                r["history_ids"],
                variant == "interaction",
            )
            for r in rows
        ]
    )
    if variant == "interaction":
        rule[low] = np.where(x[:, 9] > 0, 1.0, rule[low])
        pred["rule"] = errors(rule)
    path = OUT / f"learned_{variant}.npz"
    prob = np.ones(len(X))
    if mode == "dev":
        y = (exc[low] > 0.5).astype(float)
        keys = sorted(
            set(G), key=lambda s: hashlib.sha256(("gate-v2:" + s).encode()).digest()
        )
        folds = np.array([keys.index(k) % 5 for k in G[low]])
        oof = np.full(len(y), np.nan)
        for fold in range(5):
            m = folds == fold
            assert not set(G[low][m]) & set(G[low][~m])
            oof[m] = risk(x[m], fit(x[~m], y[~m]))
        assert np.isfinite(oof).all()
        prob[low] = oof
        best = unrestricted = (0.0, 0.0, 0.0)
        # Search on out-of-fold predictions with the previous start tolerances.
        # Precompute the effect of a given cut once for all thresholds.
        for cut in [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]:
            delta = errors(weight(speed, prob, cut, 1.0)) - baseline
            for threshold in [
                0.01,
                0.025,
                0.05,
                0.075,
                0.1,
                0.15,
                0.2,
                0.3,
                0.5,
                0.75,
                1.0,
            ]:
                diff = delta * (prob < threshold)[:, None]
                a, f = diff[groups["start"]].mean(0)
                if a <= 0.05 and f <= 0.10:
                    entry = (diff[:, 0].mean(), cut, threshold)
                    unrestricted = min(unrestricted, entry)
                    ca, cf = diff[groups["creep"]].mean(0)
                    if ca <= 0.05 and cf <= 0.10:
                        best = min(best, entry)
        _, cut, threshold = best
        _, old_cut, old_threshold = unrestricted
        np.savez(
            path,
            **fit(x, y),
            cut=cut,
            threshold=threshold,
            old_cut=old_cut,
            old_threshold=old_threshold,
        )
    else:
        with np.load(path) as m:
            cut, threshold = float(m["cut"]), float(m["threshold"])
            old_cut, old_threshold = float(m["old_cut"]), float(m["old_threshold"])
            prob[low] = risk(x, m)
    choices[variant] = [cut, threshold]
    choices[variant + "_start_only"] = [old_cut, old_threshold]
    pred[variant + "_start_only"] = errors(weight(speed, prob, old_cut, old_threshold))
    pred[variant] = errors(weight(speed, prob, cut, threshold))
    pred[variant + "_fixed"] = errors(weight(speed, prob, 0.2, 0.1))
print(mode, choices)
with (OUT / f"learned_{mode}.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow("model slice windows ADE FDE dADE dFDE".split())
    for name, m in groups.items():
        for key, a in pred.items():
            stats = [*a[m].mean(0), *(a - baseline)[m].mean(0)]
            w.writerow([key, name, m.sum(), *stats])
            if name in ("all", "hold", "creep", "start"):
                print(name, key, np.round(stats, 5))
        if name in ("moving", "decel"):
            np.testing.assert_array_equal(pred["interaction"][m], baseline[m])
(OUT / f"learned_{mode}.json").write_text(json.dumps(choices))

with (OUT / f"learned_{mode}_paired.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "reference slice drives improved_ADE dADE dFDE loADE loFDE hiADE hiFDE".split()
    )
    for key in ["Motion", "Quiet", "ego", "rule"]:
        delta = pred["interaction"] - pred[key]
        for name, m in groups.items():
            pair = np.array(
                [
                    [q.sum(), *delta[q].sum(0)]
                    for k in np.unique(G[m])
                    for q in [m & (G == k)]
                ]
            )
            rng = np.random.default_rng(2026)
            sums = pair[rng.integers(len(pair), size=(10000, len(pair)))].sum(1)
            bounds = np.quantile(sums[:, 1:] / sums[:, :1], [0.025, 0.975], axis=0)
            w.writerow(
                [
                    key,
                    name,
                    len(pair),
                    sum(pair[:, 1] < 0),
                    *delta[m].mean(0),
                    *bounds.ravel(),
                ]
            )
