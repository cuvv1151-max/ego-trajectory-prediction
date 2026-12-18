"""P3: the rule baseline PDM-Closed, replayed and reported (docs/v2_dev.md, "P3 plan").

    python -m experiments.v2_p3 dev MAP SET [JOBS]
    python -m experiments.v2_p3 report SET

dev: closed-loop replays of PDM-Closed (src/models/pdm_closed.py) on a development SET (boston
or singapore), with the pursuit tracker, as the round 9 draft names for P, and with H2, as R1
and G use. PDM-Closed is deterministic: one replay per executor. Replays are never overwritten.

report: the round 8 rows of P with pursuit against R0 and R1, of P with H2 against R1 and G
(lazy G's P5b replays), and of P with H2 against P with pursuit, with the paired drive bootstrap;
writes results/v2_p3_closed_SET.csv and the fallback shares to results/v2_p3_fallbacks_SET.json.
Nothing is selected.
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.v2_data import DEVELOPMENT, FOLDER, REPO, check_map, city, load, read_routes, signals
from experiments.v2_train import SEEDS

REPLAYS = FOLDER/"replays"
RESULTS = REPO/"results"
EXECUTORS = ("pursuit", "H2")
PAIRS = (("R0", "P pursuit"), ("R1", "P pursuit"), ("R1", "P H2"), ("G", "P H2"), ("P pursuit", "P H2"))


def output(name, executor):
    return REPLAYS/f"p3_pdm_{executor}_{name}.npz"


def dev(map_path, name, jobs=1):
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    check_map(map_path, city(name))
    todo = [e for e in EXECUTORS if not output(name, e).exists()]
    if not todo:
        print(name, "already complete", flush=True)
        return
    REPLAYS.mkdir(parents=True, exist_ok=True)
    if jobs <= 1:
        replay(map_path, name, todo)
        return
    with ProcessPoolExecutor(min(jobs, len(todo))) as pool:
        for future in as_completed([pool.submit(replay, map_path, name, [e]) for e in todo]):
            future.result()


def replay(map_path, name, executors):
    from experiments.round7_mpc import METRICS
    from experiments.round8_mpc import CONFIG
    from experiments.v2_dev_replay import index_for
    from src.datasets.route import read_groups
    from src.datasets.scene_context import Lights
    from src.evaluation.replay import stats
    from src.models import mpc, mpc_hold
    from src.models.pdm_closed import PDMClosed, Road, read_limits
    from src.simulation.executor import Pursuit
    from src.simulation.runner_v2 import run_v2
    d = load(name)
    layers, index = index_for(map_path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    road = Road(layers[0], layers[3], read_groups(map_path), index, area, read_limits(map_path))
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    for executor_name in executors:
        planner = PDMClosed(road, lights, routes)
        executor = Pursuit() if executor_name == "pursuit" else mpc_hold.make(
            "H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time() - start
        values = stats(trace, d, rings)
        calls = len(d["T"])*12
        np.savez(output(name, executor_name), planner="PDM-Closed", executor=executor_name, set=name, T=d["T"],
                 parent=d["parent"], seconds=seconds, no_lane=planner.fallbacks["no_lane"],
                 all_zero=planner.fallbacks["all_zero"], emergency=planner.fallbacks["emergency"], plans=calls, **{key: values[key] for key in METRICS})
        print(f"{name} PDM-Closed {executor_name}: mean error {values['mean_error'].mean():.4f}, overlap "
              f"{values['overlap'].mean():.4f}, off map {values['off_map'].mean():.4f}; no lane "
              f"{planner.fallbacks['no_lane']/calls:.2%}, all proposals zero {planner.fallbacks['all_zero']/calls:.2%}, "
              f"emergency brake {planner.fallbacks['emergency']/calls:.2%} of plans ({seconds:.0f} s)", flush=True)


def read(path, d):
    from experiments.round7_mpc import METRICS
    if not path.exists():
        raise SystemExit(f"Missing {path.name}")
    with np.load(path) as z:
        np.testing.assert_array_equal(z["T"], d["T"])
        return {k: z[k].astype(float) for k in METRICS}


def runs(name, d):
    """Every system per seed key; PDM-Closed has no seed, so its one replay stands for each."""
    from experiments.round7_mpc import output as round7
    from experiments.round8_mpc import output as round8
    from experiments.v2_p5 import output as lazy
    pdm = {f"P {e}": read(output(name, e), d) for e in EXECUTORS}
    out = {}
    for seed in SEEDS:
        out["R0", seed] = read(round7(name, "R0", seed), d)
        out["R1", seed] = read(round8(name, "H2", seed), d)
        out["G", seed] = read(lazy(name, seed), d)
        for key, values in pdm.items():
            out[key, seed] = values
    return out


def report(name):
    from experiments.round6_report import cohorts
    from experiments.round65_calibrate import table
    from experiments.round8_mpc import ROWS
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    d = load(name)
    g = cohorts(d)
    r = runs(name, d)
    rows = []
    for pair in PAIRS:
        rows += [[*pair, *row] for row in table(d, g, r, ROWS, pair)]
    path = RESULTS/f"v2_p3_closed_{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "clips", "drives", "reference_value",
                    "candidate_value", "difference", "low", "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([*row[:2], row[2].replace(" ", "_"), *row[3:7], *(f"{v:.6f}" for v in row[7:12]), *row[12:]]
                    for row in rows)
    for row in rows:
        if row[2] == "all seeds":
            print(*row[:2], *row[3:7], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[7:]), sep=" | ")
    fallbacks = {}
    for e in EXECUTORS:
        with np.load(output(name, e)) as z:
            fallbacks[e] = dict(no_lane=float(z["no_lane"]/z["plans"]), all_zero=float(z["all_zero"]/z["plans"]),
                                emergency=float(z["emergency"]/z["plans"]), seconds=float(z["seconds"]))
    (RESULTS/f"v2_p3_fallbacks_{name}.json").write_text(json.dumps(fallbacks, indent=2) + "\n", encoding="utf-8")
    print("fallbacks:", json.dumps(fallbacks))
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "dev":
        dev(Path(rest[0]), rest[1], int(rest[2]) if len(rest) > 2 else 1)
    elif command == "report":
        report(rest[0])
    else:
        raise SystemExit(__doc__)
