"""Round 7a: MPC executor grid on development data (docs/round7_plan.md).

    python -m experiments.round7_mpc dev MAP CITY SEED
    python -m experiments.round7_mpc report CITY
    python -m experiments.round7_mpc choose

CITY is boston (30 development drives) or singapore (100 development drives). `dev` replays R0
(calibrated fixed switch, pursuit tracker) and the eight MPC configurations for one seed, never
overwriting. `report` pairs each configuration with R0 by drive. `choose` applies the plan's
selection rule to both cities and writes results/round7_executor.json.
"""
import csv
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS, digest
from experiments.round65_calibrate import data, output as round65, policy, table
from experiments.round6_report import cohorts
from src.evaluation.replay import stats
from src.features.hdmap import map_zone
from src.models import mpc
from src.simulation.executor import Pursuit, run_with

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO/"results"
CHOICE = RESULTS/"round7_executor.json"
CITIES = {"boston": 32619, "singapore": 32648}
NAMES = ("R0", *(f"mpc{k}" for k in range(len(mpc.GRID))))
METRICS = ("mean_error", "final_error", "overlap", "off_map", "reaches_2m", "progress", "jerk_rms",
           "accel_rms", "distance")
ROWS = (("all", "overlap"), ("all", "off_map"), ("all", "mean_error"), ("hold", "reaches_2m"),
        ("near", "reaches_2m"), ("rolling", "reaches_2m"), ("moving", "mean_error"), ("all", "progress"),
        ("all", "jerk_rms"))
RULES = (("primary", "all", "overlap", "difference", "<", 0.), ("G1", "hold", "reaches_2m", "high", "<=", .015),
         ("G2", "all", "off_map", "difference", "<=", .005), ("G3", "all", "mean_error", "difference", "<=", .05),
         ("G4", "near", "reaches_2m", "difference", ">=", -.02))


def output(city, name, seed):
    return DIR/f"r7_{city}_{name}_{seed}.npz"


def check_map(map_path, city):
    with closing(sqlite3.connect(Path(map_path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        if 32600+map_zone(db) != CITIES[city]:
            raise SystemExit(f"{map_path} is not the {city} map")


def executor(name, area, d):
    if name == "R0":
        return Pursuit()
    cfg = mpc.GRID[int(name[3:])]
    return mpc.MPC(area, mpc.Traffic(d["boxes"], d["offsets"], d["times"]), cfg["contact"], cfg["map"], cfg["margin"])


def evaluate(map_path, city, seed):
    assert city in CITIES and seed in SEEDS
    check_map(map_path, city)
    todo = [n for n in NAMES if not output(city, n, seed).exists()]
    if not todo:
        print(city, seed, "already complete", flush=True)
        return
    d = data(city)
    area = None
    for name in todo:
        p = policy(seed, map_path, "calibrated")
        assert set(p.gate["drives"]).isdisjoint(d["parent"])
        if area is None:
            area = mpc.Drivable(list(p.layers[1].values()) + p.layers[2])
        p.variant, p.active, p.world, p.weights = "switch", [], [], []
        rings = list(p.layers[1].values()) + p.layers[2]
        ex = executor(name, area, d)
        start = time.time()
        trace = run_with(p, ex, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time()-start
        values = stats(trace, d, rings)
        extra = {}
        if name != "R0":
            extra["changed"] = (np.stack(ex.choices, 1) != 0).mean(1)
        np.savez(output(city, name, seed), seed=seed, name=name, city=city, split=digest(), T=d["T"],
                 parent=d["parent"], seconds=seconds, **extra, **{k: values[k] for k in METRICS})
        line = f"{city} {seed} {name} mean error {values['mean_error'].mean():.5f} ({seconds:.0f} s)"
        if name == "R0":
            with np.load(round65("calibrated", seed, city)) as z:
                gap = np.abs(z["mean_error"]-values["mean_error"]).max()
            line += f", max gap to the round 6.5 calibrated replay {gap:.1e}"
        print(line, flush=True)


def runs(city, d):
    out = {}
    for seed in SEEDS:
        for name in NAMES:
            with np.load(output(city, name, seed)) as z:
                assert (int(z["seed"]), z["name"].item(), z["split"].item()) == (seed, name, digest())
                np.testing.assert_array_equal(z["T"], d["T"])
                out[name, seed] = {k: z[k].astype(float) for k in METRICS}
    return out


def path(city):
    return RESULTS/f"round7_mpc_{city}.csv"


def report(city):
    d = data(city)
    g = cohorts(d)
    r = runs(city, d)
    rows = []
    for name in NAMES[1:]:
        rows += [[name, *row] for row in table(d, g, r, ROWS, ("R0", name))]
    with path(city).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seeds", "cohort", "metric", "clips", "drives", "R0", "mpc", "difference", "low",
                    "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([r[0], r[1].replace(" ", "_"), *r[2:6], *(f"{v:.6f}" for v in r[6:11]), *r[11:]] for r in rows)
    for r in rows:
        if r[1] == "all seeds":
            print(*r[:6], *(f"{v:+.4f}" if isinstance(v, float) else v for v in r[6:]), sep=" | ")


def checks(city):
    with path(city).open(encoding="utf-8") as f:
        rows = {(r["config"], r["cohort"], r["metric"]): r for r in csv.DictReader(f) if r["seeds"] == "all_seeds"}
    out = {}
    for name in NAMES[1:]:
        result = {}
        for label, cohort, metric, stat, sign, limit in RULES:
            value = float(rows[name, cohort, metric][stat])
            result[label] = value < limit if sign == "<" else value <= limit if sign == "<=" else value >= limit
        out[name] = dict(checks=result, overlap=float(rows[name, "all", "overlap"]["mpc"]))
    return out


def choose():
    per_city = {city: checks(city) for city in CITIES}
    qualifying = [n for n in NAMES[1:] if all(all(per_city[c][n]["checks"].values()) for c in CITIES)]
    chosen = min(qualifying, key=lambda n: np.mean([per_city[c][n]["overlap"] for c in CITIES])) if qualifying else None
    record = dict(plan="docs/round7_plan.md", grid=list(mpc.GRID), checks=per_city, qualifying=qualifying,
                  chosen=chosen, config=mpc.GRID[int(chosen[3:])] if chosen else None,
                  executor="mpc" if chosen else "pursuit")
    if CHOICE.exists() and json.loads(CHOICE.read_text(encoding="utf-8")) != record:
        raise SystemExit("A different executor choice is already recorded")
    CHOICE.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("qualifying:", qualifying, "| chosen:", chosen, record["config"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    command = sys.argv[1]
    if command == "dev":
        evaluate(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif command == "report":
        report(sys.argv[2])
    elif command == "choose":
        choose()
    else:
        raise SystemExit(f"Unknown command {command!r}")
