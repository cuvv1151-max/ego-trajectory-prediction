"""Round 6.5 fix B1: is there a start cue without a lead vehicle? (docs/round65_plan.md)

    python -m experiments.round65_cue MAP

Boston training drives only. Takes stopped situations without a lead vehicle at t = 0
(initial speed below 0.1 m/s), labels starts (2 m within 6 s) against holds (within 0.5 m),
and compares drive-grouped 4-fold cross-validated logistic models on the 14 gate inputs with
and without the pre-registered candidate cues. Fix B stops if the AUC with cues is below 0.70.
Writes results/round65_cue.json once.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.history5 import TRAIN
from experiments.multicity_split import ROOT, load
from experiments.round6_report import cohorts
from experiments.round65_split import write_once
from src.features.hdmap import match, read_map
from src.features.signals import SignalContext
from src.features.start import FEATURES, initial_features
from src.models.start_gate import design, fit, sigmoid

REPO = Path(__file__).resolve().parents[1]
RESULT = REPO/"results"/"round65_cue.json"
CANDIDATES = ("signalized", "stop_distance", "red", "green", "unknown", "recent_change", "intersection")
FOLDS = 4
THRESHOLD = .70
SEED = 20261212


def cue_columns(lights, layers, pose, tick):
    """Signal state and stop-region distance of the ego approach, and the junction flag."""
    s = lights.features(pose, tick)
    _, geo, _, _ = match(pose[:, :2], pose[:, 2], *layers[:3])
    return np.column_stack([s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 5]+s[:, 6], s[:, 4], geo[:, 5]])


def candidates(d, map_path, layers, signals):
    return cue_columns(SignalContext(map_path, layers, signals, d), layers, d["poses"][:, 4], 0)


def situations(d):
    """Mask of stopped clips without a lead vehicle that are starts or holds, and the start label."""
    g = cohorts(d)
    speed = np.linalg.norm(d["poses"][:, 4, :2]-d["poses"][:, 3, :2], axis=1)/(-d["times"][:, 3])
    x = initial_features(d)
    use = (speed < .1) & (g["start"] | g["hold"]) & (x[:, FEATURES.index("lead")] == 0)
    return use, g["start"], x


def folds(parent):
    drives = np.array(sorted(set(parent)))
    order = np.random.default_rng(SEED).permutation(len(drives))
    fold_of = {drives[j]: i % FOLDS for i, j in enumerate(order)}
    return np.array([fold_of[p] for p in parent])


def cross_validated(x, y, fold):
    out = np.zeros(len(y))
    for k in range(FOLDS):
        test = fold == k
        mu, sd, b, _ = fit(x[~test], y[~test])
        out[test] = sigmoid(design(x[test], mu, sd) @ b)
    return out


def auc(score, y):
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        raise ValueError("Need both starts and holds")
    r = rankdata(score)
    return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))


def drive_interval(score, y, parent, draws=2000):
    labels, ix = np.unique(parent, return_inverse=True)
    groups = [np.flatnonzero(ix == k) for k in range(len(labels))]
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(draws):
        take = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
        if 0 < y[take].sum() < len(take):
            values.append(auc(score[take], y[take]))
    return [float(v) for v in np.quantile(values, [.025, .975])]


def gather(map_path):
    layers = read_map(map_path)
    xs, cs, ys, parents = [], [], [], []
    for part in TRAIN:
        d = load(part)
        use, start, x = situations(d)
        c = candidates(d, map_path, layers, ROOT/part/"signals.npz")
        xs.append(x[use]), cs.append(c[use]), ys.append(start[use]), parents.append(d["parent"][use])
        print(part, int(use.sum()), "situations,", int(start[use].sum()), "starts", flush=True)
    return np.vstack(xs), np.vstack(cs), np.concatenate(ys), np.concatenate(parents)


def evaluate(x, c, y, parent):
    fold = folds(parent)
    gate = cross_validated(x, y.astype(float), fold)
    both = cross_validated(np.c_[x, c], y.astype(float), fold)
    value = auc(both, y)
    coverage = {name: int(c[:, j].astype(bool).sum()) for j, name in enumerate(CANDIDATES) if name != "stop_distance"}
    return dict(plan="docs/round65_plan.md", drives=len(set(parent)), starts=int(y.sum()),
                holds=int((~y).sum()), candidates=list(CANDIDATES), coverage=coverage,
                auc_gate_inputs=auc(gate, y), auc_with_cues=value,
                interval_gate_inputs=drive_interval(gate, y, parent), interval_with_cues=drive_interval(both, y, parent),
                threshold=THRESHOLD, verdict="feasible" if value >= THRESHOLD else "stop")


def main(map_path):
    result = evaluate(*gather(map_path))
    write_once(RESULT, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
