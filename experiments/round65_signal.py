"""Round 6.5 fix B2: a second start gate for stops without a lead vehicle (docs/round65_plan.md).

    python -m experiments.round65_signal fit MAP
    python -m experiments.round65_signal dev MAP SEED
    python -m experiments.round65_signal sgdev MAP SEED
    python -m experiments.round65_signal report [boston|singapore]

`fit` runs only if B1 was feasible. It fits the second gate on the B1 situations of the Boston
training drives (14 gate inputs plus the candidate cues, threshold at the 98th percentile of
training holds). The replays open the start experts when either gate opens, and are compared
with the current fixed switch replays written by round65_calibrate. Development only.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS, METRICS, Dynamic, digest, history, context
from experiments.history59 import Mix, restore, revision
from experiments.multicity_split import ROOT
from experiments.round6_report import cohorts, contrast
from experiments.round65_calibrate import data, output as baseline
from experiments.round65_cue import CANDIDATES, RESULT as FEASIBILITY, cue_columns, gather
from experiments.round65_prepare import folder
from src.evaluation.replay import stats
from src.features.signals import SignalContext
from src.features.start import FEATURES, features, initial_features
from src.models.start import Expert
from src.models.start_gate import choose, design, fit, sigmoid
from src.simulation.replay import run

GATE = DIR/"h65_cue_gate.npz"
RESULTS = Path(__file__).resolve().parents[1]/"results"
LEAD = FEATURES.index("lead")


def fit_gate(map_path):
    verdict = json.loads(FEASIBILITY.read_text(encoding="utf-8"))["verdict"]
    if verdict != "feasible":
        raise SystemExit("Fix B stopped at B1; no second gate is fitted")
    x, c, y, parent = gather(map_path)
    mu, sd, b, cut = fit(np.c_[x, c], y.astype(float))
    np.savez(GATE, split=digest(), drives=sorted(set(parent)), candidates=np.array(CANDIDATES),
             mu=mu, sd=sd, b=b, cut=cut, starts=int(y.sum()), holds=int((~y).sum()))
    print("second gate: threshold", round(float(cut[0]), 4), "from", int((~y).sum()), "holds", flush=True)


def read_gate():
    with np.load(GATE) as z:
        if z["split"].item() != digest() or tuple(z["candidates"]) != CANDIDATES:
            raise ValueError("Second gate does not match the split or the candidates")
        return {k: z[k] for k in ("mu", "sd", "b", "cut", "drives")}


def second(x, c, gate):
    """Open only for a stopped ego vehicle without a lead vehicle whose score passes the threshold."""
    s = sigmoid(design(np.c_[x, c], gate["mu"], gate["sd"]) @ gate["b"])
    return (x[:, 0] < .1) & (x[:, LEAD] == 0) & (s > gate["cut"][0])


class Cue(Dynamic):
    """Dynamic routing in which the second gate can also open the start experts."""

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        seq, prior = history(raw)
        ctx = context(raw, actors, pose, prior, self.layers, self.lengths)
        x = features(raw)
        extra = second(x, cue_columns(self.lights, self.layers, pose, len(self.active)), self.cue)
        self.extra.append(extra)
        active = choose(x, self.gate, self.name) | extra
        self.active.append(active)
        a, b = [net(seq, prior, ctx)[0].numpy() for net in self.models]
        return np.where(active[:, None, None], b, a)


class CueMix(Mix, Cue):
    pass


def signals(city):
    return ROOT/"dev"/"signals.npz" if city == "boston" else folder("development")/"signals.npz"


def output(seed, city):
    return DIR/(f"h65_dev_cue_{seed}.npz" if city == "boston" else f"h65_sgdev_cue_{seed}.npz")


def evaluate(map_path, seed, city):
    assert seed in SEEDS
    if output(seed, city).exists():
        print(seed, "cue already complete", flush=True)
        return
    d = data(city)
    with np.load(DIR/"h55_gate.npz") as z:
        gate = dict(z)
    p = CueMix(gate, seed, map_path, "lead")
    p.hard = restore(Expert(), "h58_hard", seed)
    p.weighted = restore(Expert(), "h57", seed)
    p.router = None
    p.cue = read_gate()
    assert set(gate["drives"]).isdisjoint(d["parent"]) and set(p.cue["drives"]).isdisjoint(d["parent"])
    p.lights = SignalContext(map_path, p.layers, signals(city), d)
    p.variant, p.active, p.world, p.weights, p.extra = "switch", [], [], [], []
    rings = list(p.layers[1].values()) + p.layers[2]
    trace = run(p, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
    values = stats(trace, d, rings)
    np.savez(output(seed, city), seed=seed, variant="cue", split=digest(), T=d["T"], parent=d["parent"],
             first=p.first, active=np.stack(p.active, 1), extra=np.stack(p.extra, 1),
             revision=revision(np.stack(p.world, 1)), **{k: values[k] for k in METRICS})
    print(seed, "cue", round(float(values["mean_error"].mean()), 5), "saved,", "second gate ever open on",
          int(np.stack(p.extra, 1).any(1).sum()), "clips", flush=True)


ROWS = (("near_no_lead", "reaches_2m"), ("near_lead", "reaches_2m"), ("near", "reaches_2m"),
        ("rolling", "reaches_2m"), ("hold", "reaches_2m"), ("all", "mean_error"),
        ("all", "overlap"), ("all", "off_map"))


def report(city="boston"):
    d = data(city)
    g = cohorts(d)
    lead = initial_features(d)[:, LEAD] > 0
    g["near_no_lead"], g["near_lead"] = g["near"] & ~lead, g["near"] & lead
    runs, opened = {}, []
    for seed in SEEDS:
        with np.load(baseline("switch", seed, city)) as a, np.load(output(seed, city)) as b:
            assert a["split"].item() == b["split"].item() == digest()
            np.testing.assert_array_equal(a["T"], d["T"])
            np.testing.assert_array_equal(b["T"], d["T"])
            runs["switch", seed] = {k: a[k].astype(float) for k in METRICS}
            runs["cue", seed] = {k: b[k].astype(float) for k in METRICS}
            opened.append(b["extra"].any(1))
    opened = np.mean(opened, 0)
    for name in ("near_no_lead", "near_lead", "hold", "moving"):
        if not g[name].any():
            continue
        print(f"{city}: second gate ever open on {100*opened[g[name]].mean():.1f}% of {name} clips "
              f"({int(g[name].sum())})", flush=True)
    rows = []
    for label, seeds in (("all seeds", SEEDS), *((f"seed {s}", (s,)) for s in SEEDS)):
        for cohort, metric in ROWS:
            m = g[cohort]
            if not m.any():
                continue
            a, b = (np.mean([runs[v, s][metric] for s in seeds], 0)[m] for v in ("switch", "cue"))
            rows.append([label, cohort, metric, int(m.sum()), len(set(d["parent"][m])), a.mean(), b.mean(),
                         *contrast(b-a, d["parent"][m])])
    with (RESULTS/f"round65_cue_{city}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seeds", "cohort", "metric", "clips", "drives", "switch", "cue", "difference", "low", "high",
                    "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([r[0].replace(" ", "_"), *r[1:5], *(f"{v:.6f}" for v in r[5:10]), *r[10:]] for r in rows)
    for row in rows:
        print(*row[:5], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[5:]), sep=" | ")


if __name__ == "__main__":
    torch.set_num_threads(2)
    command = sys.argv[1]
    if command == "fit":
        fit_gate(Path(sys.argv[2]))
    elif command in ("dev", "sgdev"):
        evaluate(Path(sys.argv[2]), int(sys.argv[3]), "boston" if command == "dev" else "singapore")
    elif command == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else "boston")
    else:
        raise SystemExit(f"Unknown command {command!r}")
