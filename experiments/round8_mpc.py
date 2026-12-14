"""Round 8 development: the three hold-rule MPC candidates (docs/round8_plan.md).

    python -m experiments.round8_mpc dev MAP CITY SEED
    python -m experiments.round8_mpc report CITY
    python -m experiments.round8_mpc select

`dev` replays H0, H1 and H2 on every development clip of CITY for one seed, never overwriting.
The R0 reference is the round 7 grid replay r7_{city}_R0_{seed}.npz, which reproduced the
round 6.5 calibrated replay exactly. `select` applies the plan's rule and writes
results/round8_selection.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS, digest
from experiments.round65_calibrate import data, policy, table
from experiments.round6_report import cohorts
from experiments.round7_mpc import METRICS, RULES, check_map, output as round7
from src.evaluation.replay import stats
from src.features.hdmap import read_map
from src.models import mpc, mpc_hold
from src.simulation.executor import run_with

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO/"results"
SELECTION = RESULTS/"round8_selection.json"
CITIES = ("boston", "singapore")
NAMES = tuple(mpc_hold.CANDIDATES)
CONFIG = mpc.GRID[2]
ROWS = (("all", "overlap"), ("all", "off_map"), ("all", "mean_error"), ("hold", "reaches_2m"),
        ("near", "reaches_2m"), ("rolling", "reaches_2m"), ("moving", "mean_error"), ("all", "progress"),
        ("all", "jerk_rms"))


def output(city, name, seed):
    return DIR/f"r8_{city}_{name}_{seed}.npz"


def evaluate(map_path, city, seed):
    assert city in CITIES and seed in SEEDS
    check_map(map_path, city)
    todo = [n for n in NAMES if not output(city, n, seed).exists()]
    if not todo:
        print(city, seed, "already complete", flush=True)
        return
    d = data(city)
    layers = read_map(map_path)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    for name in todo:
        p = policy(seed, map_path, "calibrated")
        assert set(p.gate["drives"]).isdisjoint(d["parent"])
        p.variant, p.active, p.world, p.weights = "switch", [], [], []
        ex = mpc_hold.make(name, area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_with(p, ex, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time()-start
        values = stats(trace, d, rings)
        np.savez(output(city, name, seed), seed=seed, name=name, city=city, split=digest(), T=d["T"],
                 parent=d["parent"], seconds=seconds, changed=(np.stack(ex.choices, 1) != 0).mean(1),
                 **{k: values[k] for k in METRICS})
        print(f"{city} {seed} {name} mean error {values['mean_error'].mean():.5f} ({seconds:.0f} s)", flush=True)


def runs(city, d):
    out = {}
    for seed in SEEDS:
        with np.load(round7(city, "R0", seed)) as z:
            assert int(z["seed"]) == seed and z["split"].item() == digest()
            np.testing.assert_array_equal(z["T"], d["T"])
            out["R0", seed] = {k: z[k].astype(float) for k in METRICS}
        for name in NAMES:
            with np.load(output(city, name, seed)) as z:
                assert (int(z["seed"]), z["name"].item(), z["split"].item()) == (seed, name, digest())
                np.testing.assert_array_equal(z["T"], d["T"])
                out[name, seed] = {k: z[k].astype(float) for k in METRICS}
    return out


def path(city):
    return RESULTS/f"round8_mpc_{city}.csv"


def report(city):
    d = data(city)
    g = cohorts(d)
    r = runs(city, d)
    rows = []
    for name in NAMES:
        rows += [[name, *row] for row in table(d, g, r, ROWS, ("R0", name))]
    with path(city).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "seeds", "cohort", "metric", "clips", "drives", "R0", "candidate_value", "difference",
                    "low", "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([r[0], r[1].replace(" ", "_"), *r[2:6], *(f"{v:.6f}" for v in r[6:11]), *r[11:]] for r in rows)
    for r in rows:
        if r[1] == "all seeds":
            print(*r[:6], *(f"{v:+.4f}" if isinstance(v, float) else v for v in r[6:]), sep=" | ")


def checks(city):
    with path(city).open(encoding="utf-8") as f:
        rows = {(r["candidate"], r["cohort"], r["metric"]): r for r in csv.DictReader(f) if r["seeds"] == "all_seeds"}
    out = {}
    for name in NAMES:
        result = {}
        for label, cohort, metric, stat, sign, limit in RULES:
            value = float(rows[name, cohort, metric][stat])
            result[label] = value < limit if sign == "<" else value <= limit if sign == "<=" else value >= limit
        out[name] = dict(checks=result, overlap=float(rows[name, "all", "overlap"]["candidate_value"]))
    return out


def select():
    per_city = {city: checks(city) for city in CITIES}
    qualifying = [n for n in NAMES if all(all(per_city[c][n]["checks"].values()) for c in CITIES)]
    chosen = min(qualifying, key=lambda n: np.mean([per_city[c][n]["overlap"] for c in CITIES])) if qualifying else None
    record = dict(plan="docs/round8_plan.md", config=CONFIG, candidates=mpc_hold.CANDIDATES, checks=per_city,
                  qualifying=qualifying, chosen=chosen, comparisons=(["C1"] if chosen else []) + ["C3"],
                  systems=["R0", "R1", "S"] if chosen else ["R0", "S"])
    if SELECTION.exists() and json.loads(SELECTION.read_text(encoding="utf-8")) != record:
        raise SystemExit("A different selection is already recorded")
    SELECTION.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("qualifying:", qualifying, "| chosen:", chosen, "| comparisons:", record["comparisons"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    command = sys.argv[1]
    if command == "dev":
        evaluate(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif command == "report":
        report(sys.argv[2])
    elif command == "select":
        select()
    else:
        raise SystemExit(f"Unknown command {command!r}")
