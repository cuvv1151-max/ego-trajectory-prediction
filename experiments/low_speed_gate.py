from src.settings import OUT, CFG, ROOT

"""Frozen nuScenes models. Run the lock, dev and test commands in README."""
from pathlib import Path
import sys, json, csv, hashlib
import numpy as np

p = OUT
mode = sys.argv[1]
assert mode in ("dev", "test")
split = (p / "gate_split.json").read_text()
assert (
    hashlib.sha256(split.encode()).hexdigest()
    == "8383630f6bb596ac528ab1ce6c26157085b29388dae906e20a510b3fbefffbce"
)
logs = json.loads(split)
choice = p / "choice_final.json"
if mode == "test":
    chosen = json.loads(choice.read_text())["gate"]
with np.load(p / "target.npz") as z:
    keep = np.array([logs[n]["partition"] == mode for n in z["log"]])
    assert np.all(z["partition"][keep] == "reserve")
    X, Y, B, G, L, S, T, dec = [
        z[k][keep] for k in ("X", "Y", "B", "parent", "log", "S", "T", "dec")
    ]


# Gates use only observed positions and time steps.
def gates(x):
    xy = np.column_stack((x[:, :8], np.zeros((len(x), 2)))).reshape(-1, 5, 2)
    v = np.linalg.norm(np.diff(xy, axis=1), axis=2) / x[:, 8:12]
    speed = v[:, -1]
    low = speed < 0.5
    g = {
        "Motion": np.ones(len(x)),
        "CV": np.zeros(len(x)),
        "hard": 1.0 - low,
        "linear": np.minimum(speed / 0.5, 1.0),
    }
    for n in (2, 4):
        for threshold in (0.05, 0.15, 0.3):
            quiet = v[:, -n:].max(1) < threshold
            for cut in (0.05, 0.10, 0.15, 0.20, 0.25, 0.5, 0.75, 1.0):
                g[f"quiet_{n}_{threshold}_{cut}"] = 1.0 - cut * quiet
    return speed, g


speed, g = gates(X)
low = speed < 0.5
# Evaluation-only groups use maximum future displacement from current position.

exc = np.linalg.norm(Y, axis=2).max(1)
masks = {
    "all": np.ones(len(X), bool),
    "low": low,
    "hold": low & (exc <= 0.5),
    "creep": low & (exc > 0.5) & (exc < 2),
    "start": low & (exc >= 2),
    "moving": ~low,
    "lead_decel": dec,
}
if mode == "test":
    g = {k: g[k] for k in dict.fromkeys(["CV", "Motion", "hard", "linear", chosen])}
seeds = [17, 37, 73]
res = []
for seed in seeds:
    with np.load(p / f"motion_{seed}.npz") as w:
        x = (X - w["mean"]) / np.maximum(w["std"], 0.01)
        res.append(
            ((np.tanh(x @ w["w"] + w["b"]) @ w["u"] + w["c"]) * w["scale"]).reshape(
                -1, 6, 2
            )
        )
rows = []
scores = {}
errors = {}
for key, weight in g.items():
    e = np.stack(
        [np.linalg.norm(B + weight[:, None, None] * r - Y, axis=2) for r in res]
    )
    errors[key] = np.column_stack([e.mean((0, 2)), e[:, :, -1].mean(0)])
    scores[key] = {}
    for name, m in masks.items():
        assert m.any()
        for seed, arr in zip(seeds + ["mean"], [*e, e.mean(0)]):
            ade, fde = arr[m].mean(), arr[m, -1].mean()
            rows.append([mode, key, name, seed, m.sum(), len(set(G[m])), ade, fde])
        scores[key][name] = [ade, fde]
if mode == "dev":
    # Minimum overall ADE subject to <= 5 cm start ADE and <= 10 cm start FDE degradation.
    ok = [
        k
        for k in g
        if k != "CV"
        and all(
            scores[k]["start"][i] <= scores["Motion"]["start"][i] + t
            for i, t in enumerate((0.05, 0.10))
        )
    ]
    chosen = min(ok, key=lambda k: scores[k]["all"][0])
    s = json.dumps({"gate": chosen, "eligible": ok}, indent=2)
    if choice.exists():
        assert choice.read_text() == s
    else:
        choice.write_text(s)
print(
    mode,
    len(set(G)),
    len(set(L)),
    len(set(S)),
    len(X),
    chosen,
    "affected",
    sum(g[chosen] != 1),
)


def save(filename, header, rows):
    with (p / (mode + "_" + filename + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


save("scores", "split model group seed windows drives ADE FDE", rows)
save(
    "cases",
    "parent log scene frame speed excursion gate_weight motion_ADE motion_FDE chosen_ADE chosen_FDE",
    zip(G, L, S, T, speed, exc, g[chosen], *errors["Motion"].T, *errors[chosen].T),
)
ci = []
for name, m in masks.items():
    delta = errors[chosen] - errors["Motion"]
    pairs = np.array(
        [[q.sum(), *delta[q].sum(0)] for k in np.unique(G[m]) for q in [m & (G == k)]]
    )
    idx = np.random.default_rng(2026).integers(len(pairs), size=(10000, len(pairs)))
    a = pairs[idx].sum(1)
    bounds = np.quantile(a[:, 1:] / a[:, :1], [0.025, 0.975], axis=0)
    ci.append(
        [name, len(pairs), *delta[m].mean(0), *bounds.ravel(), sum(pairs[:, 1] < 0)]
    )
    print(
        name,
        m.sum(),
        len(pairs),
        *[
            k + ":" + str(np.round(scores[k][name], 4))
            for k in dict.fromkeys(["Motion", "hard", "linear", chosen])
        ],
        np.round(bounds[:, 0], 4),
    )
save(
    "paired",
    "group drives delta_ADE delta_FDE low_ADE low_FDE high_ADE high_FDE improved_drives",
    ci,
)
