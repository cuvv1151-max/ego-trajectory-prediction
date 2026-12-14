"""Round 6.5 fix A: calibrate each seed's quadratic base model (docs/round65_plan.md).

    python -m experiments.round65_calibrate fit
    python -m experiments.round65_calibrate dev MAP SEED
    python -m experiments.round65_calibrate sgdev MAP SEED
    python -m experiments.round65_calibrate report [boston|singapore]

`fit` uses the four Boston training parts only and writes h65_calibration_{seed}.npz.
`dev` replays every Boston development clip, and `sgdev` every Singapore development clip,
with the current fixed switch and with the calibrated base model. `report` compares them by
paired drive bootstrap, with and without seed 17. Development only.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.history5 import TRAIN, History5, fetch
from experiments.history55 import DIR, SEEDS, METRICS, digest
from experiments.history59 import Mix, restore, revision
from experiments.multicity_split import load
from experiments.round6_report import cohorts, contrast
from experiments.round65_prepare import load_part
from src.evaluation.replay import stats
from src.models import calibration
from src.models.checkpoints import load_model
from src.models.start import Expert
from src.simulation.replay import run

VARIANTS = ("switch", "calibrated")
CITIES = ("boston", "singapore")
RESULTS = Path(__file__).resolve().parents[1]/"results"


def base_model(seed):
    return load_model(History5("transformer", "quadratic"), DIR/f"h5_fusion_{seed}.pt", seed=seed,
                      split=digest(), mode="fusion", scale_kind="quadratic")


def path(seed):
    return DIR/f"h65_calibration_{seed}.npz"


@torch.no_grad()
def fit_seed(seed):
    seq, prior, ctx, truth, _ = fetch(list(TRAIN))
    pred = base_model(seed)(seq, prior, ctx)[0].numpy()
    a, c, n = calibration.fit(pred, truth.numpy(), prior.numpy())
    np.savez(path(seed), seed=seed, split=digest(), parts=np.array(TRAIN), a=a, c=c, n=n)
    return a, c, n


def read(seed):
    with np.load(path(seed)) as z:
        if z["split"].item() != digest() or int(z["seed"]) != seed or tuple(z["parts"]) != tuple(TRAIN):
            raise ValueError(f"Calibration {path(seed).name} does not match the training split")
        return z["a"], z["c"]


class Calibrated:
    """Wrap a base model so every plan it returns is calibrated."""

    def __init__(self, net, a, c):
        self.net, self.a, self.c = net, a, c

    def __call__(self, seq, prior, ctx):
        out = self.net(seq, prior, ctx)
        fixed = calibration.apply(out[0].numpy(), torch.as_tensor(prior).numpy(), self.a, self.c)
        return (torch.from_numpy(fixed), *out[1:])


def policy(seed, map_path, variant):
    assert variant in VARIANTS
    with np.load(DIR/"h55_gate.npz") as z:
        gate = dict(z)
    p = Mix(gate, seed, map_path, "lead")
    p.hard = restore(Expert(), "h58_hard", seed)
    p.weighted = restore(Expert(), "h57", seed)
    p.router = None
    if variant == "calibrated":
        p.models[0] = Calibrated(p.models[0], *read(seed))
    return p


def output(variant, seed, city="boston"):
    return DIR/(f"h65_dev_{variant}_{seed}.npz" if city == "boston" else f"h65_sgdev_{variant}_{seed}.npz")


def data(city):
    assert city in CITIES
    return load("dev") if city == "boston" else load_part("development")


def evaluate(map_path, seed, city="boston"):
    assert seed in SEEDS
    d = data(city)
    for variant in VARIANTS:
        if output(variant, seed, city).exists():
            print(seed, variant, "already complete", flush=True)
            continue
        p = policy(seed, map_path, variant)
        assert set(p.gate["drives"]).isdisjoint(d["parent"])
        p.variant, p.active, p.world, p.weights = "switch", [], [], []
        rings = list(p.layers[1].values()) + p.layers[2]
        trace = run(p, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        values = stats(trace, d, rings)
        np.savez(output(variant, seed, city), seed=seed, variant=variant, split=digest(), T=d["T"],
                 parent=d["parent"], first=p.first, active=np.stack(p.active, 1),
                 revision=revision(np.stack(p.world, 1)), **{k: values[k] for k in METRICS})
        print(seed, variant, round(float(values["mean_error"].mean()), 5), "saved", flush=True)


ROWS = (("all", "mean_error"), ("all", "final_error"), ("moving", "mean_error"),
        ("rolling", "reaches_2m"), ("near", "reaches_2m"), ("hold", "reaches_2m"),
        ("all", "overlap"), ("all", "off_map"))


def runs(d, city="boston"):
    out = {}
    for seed in SEEDS:
        for variant in VARIANTS:
            with np.load(output(variant, seed, city)) as z:
                assert (int(z["seed"]), z["variant"].item(), z["split"].item()) == (seed, variant, digest())
                np.testing.assert_array_equal(z["T"], d["T"])
                out[variant, seed] = {k: z[k].astype(float) for k in METRICS}
        reference = DIR/f"h59_full_switch_{seed}.npz"
        if city == "boston" and reference.exists():
            with np.load(reference) as z:
                np.testing.assert_array_equal(z["T"], d["T"])
                gap = np.abs(z["mean_error"]-out["switch", seed]["mean_error"]).max()
            print(f"seed {seed}: switch replay vs round 5.9 full replay, max mean_error gap {gap:.2e}", flush=True)
    return out


def table(d, g, r, wanted, variants=VARIANTS):
    """Seed-mean contrasts of the second variant against the first, for all seeds, without seed 17 and per seed."""
    rows = []
    for label, seeds in (("all seeds", SEEDS), ("seeds 37 and 73", tuple(s for s in SEEDS if s != 17)),
                         *((f"seed {s}", (s,)) for s in SEEDS)):
        for cohort, metric in wanted:
            m = g[cohort]
            if not m.any():
                continue
            a, b = (np.mean([r[v, s][metric] for s in seeds], 0)[m] for v in variants)
            rows.append([label, cohort, metric, int(m.sum()), len(set(d["parent"][m])), a.mean(), b.mean(),
                         *contrast(b-a, d["parent"][m])])
    return rows


def write_table(path, rows, variants=VARIANTS):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seeds", "cohort", "metric", "clips", "drives", *variants, "difference", "low",
                    "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([r[0].replace(" ", "_"), *r[1:5], *(f"{v:.6f}" for v in r[5:10]), *r[10:]] for r in rows)
    for row in rows:
        print(*row[:5], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[5:]), sep=" | ")


def cohorts_with_map(d):
    g, wanted = cohorts(d), ROWS
    if "on_map" in d:
        g["on_map"] = d["on_map"].astype(bool)
        wanted = ROWS + (("on_map", "mean_error"),)
    return g, wanted


def report(city="boston"):
    d = data(city)
    g, wanted = cohorts_with_map(d)
    write_table(RESULTS/f"round65_calibration_{city}.csv", table(d, g, runs(d, city), wanted))


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "fit":
        for s in SEEDS:
            a, c, n = fit_seed(s)
            print(s, n, np.round(a, 4).tolist(), np.round(c, 4).tolist(), flush=True)
    elif sys.argv[1] in ("dev", "sgdev"):
        evaluate(Path(sys.argv[2]), int(sys.argv[3]), "boston" if sys.argv[1] == "dev" else "singapore")
    elif sys.argv[1] == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else "boston")
    else:
        raise SystemExit(f"Unknown command {sys.argv[1]!r}")
