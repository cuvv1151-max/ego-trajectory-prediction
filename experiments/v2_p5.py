"""P5b: G computed lazily, its planning time, its replays and the written decision (docs/v2_dev.md).

    python -m experiments.v2_p5 time MAP
    python -m experiments.v2_p5 dev MAP SET [JOBS]
    python -m experiments.v2_p5 report SET
    python -m experiments.v2_p5 decide

time: the P5 harness (experiments/v2_latency.py) on the same 100 Boston development clips, timing
R1, G and G computed lazily (src/simulation/v2_lazy.py) in one run; writes
results/v2_p5_latency_boston.json. The budget stays the one P5 fixed.

dev: closed-loop replays of lazy G with H2 for seeds 17, 37 and 73 on a development SET (boston or
singapore), never overwritten.

report: the round 8 rows of lazy G against R1 and against G (P2d's D_route HS replays), with the
paired drive bootstrap, and how many clips give exactly G's values; writes
results/v2_p5_closed_SET.csv and results/v2_p5_agreement_SET.json.

decide: the P5b rule; writes results/v2_p5_decision.json.
"""
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.v2_data import DEVELOPMENT, FOLDER, REPO, check_map, city, load, read_routes, signals
from experiments.v2_p2_dev import MARGINS, chosen_recipe, model_path, output as p2_output, qualifies, r0_planner
from experiments.v2_train import SEEDS

REPLAYS = FOLDER/"replays"
RESULTS = REPO/"results"
BUDGET = RESULTS/"v2_latency_boston.json"
LATENCY = RESULTS/"v2_p5_latency_boston.json"
DECISION = RESULTS/"v2_p5_decision.json"
SELECTION = RESULTS/"v2_p2d_selection.json"
G = "D_route HS"
LAZY = "D_route HL"
CLOSE = .005  # P5b: lazy G's two-city mean error within this many metres of G's


def output(name, seed):
    return REPLAYS/f"p5_D_route_{seed}_HL_H2_{name}.npz"


# ---------------------------------------------------------------- timing

def timing(map_path):
    import platform
    import torch
    from experiments import v2_latency as harness
    from experiments.round8_mpc import CONFIG
    from experiments.v2_dev_replay import index_for
    from src.datasets.scene_context import Lights
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import V1Policy
    from src.simulation.v2_lazy import LazyHybrid
    from src.simulation.v2_policy import HybridPlanner, V2Planner, load_model
    torch.set_num_threads(harness.THREADS)
    name, seed = "boston", harness.SEED
    check_map(map_path, city(name))
    d = load(name)
    layers, index = index_for(map_path, name)
    area = mpc.Drivable(list(layers[1].values()) + layers[2])
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    clips = np.sort(np.random.default_rng(0).choice(len(d["T"]), harness.WARMUP + budget["clips"], replace=False))
    model, saved = load_model(model_path("D_route", seed))
    assert (saved["seed"], saved["variant"]) == (seed, "route")
    r0 = r0_planner(seed, map_path, d)

    def fresh_r0():
        r0.variant, r0.active, r0.world, r0.weights = "switch", [], [], []
        return V1Policy(r0)
    systems = {
        "R1": lambda i, single: fresh_r0(),
        "G": lambda i, single: HybridPlanner(
            fresh_r0(), V2Planner(model, index, harness.Shifted(lights, i), [routes[i]], samples=16, seed=seed), "switch"),
        "G_lazy": lambda i, single: LazyHybrid(fresh_r0(), model, index, harness.Shifted(lights, i), [routes[i]],
                                               seed=seed),
    }
    executor = lambda single: mpc_hold.make("H2", area, mpc_hold.Traffic(single["boxes"], single["offsets"],
                                                                          single["times"]), CONFIG)
    start = time.time()
    calls = harness.measure(d, clips, systems, executor)
    record = dict(set=name, clips=budget["clips"], seed=seed, threads=torch.get_num_threads(),
                  budget_ms=budget["R1"]["median"], budget_from=BUDGET.name,
                  machine=dict(python=platform.python_version(), torch=torch.__version__,
                               processor=platform.processor(), cpus=os.cpu_count()),
                  **{k: harness.summary([c["total"] for c in v]) for k, v in calls.items()},
                  G_lazy_parts={part: harness.summary([c[f"seconds_{part}"] for c in calls["G_lazy"]])
                                for part in ("v1", "tokens", "model")},
                  minutes=round((time.time() - start)/60, 1))
    LATENCY.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print("wrote", LATENCY.relative_to(REPO))


# ---------------------------------------------------------------- replays

def dev(map_path, name, jobs=1):
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    check_map(map_path, city(name))
    todo = [s for s in SEEDS if not output(name, s).exists()]
    if not todo:
        print(name, "already complete", flush=True)
        return
    REPLAYS.mkdir(parents=True, exist_ok=True)
    if jobs <= 1:
        replay(map_path, name, todo)
        return
    threads = max(1, (os.cpu_count() or 1)//jobs)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(replay, map_path, name, [s], threads) for s in todo]):
            future.result()


def replay(map_path, name, seeds, threads=None):
    import torch
    from experiments.round7_mpc import METRICS
    from experiments.round8_mpc import CONFIG
    from experiments.v2_dev_replay import index_for
    from src.datasets.scene_context import Lights
    from src.evaluation.replay import stats
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import V1Policy, run_v2
    from src.simulation.v2_lazy import LazyHybrid
    from src.simulation.v2_policy import load_model
    if threads:
        torch.set_num_threads(threads)
    d = load(name)
    layers, index = index_for(map_path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    for seed in seeds:
        path = model_path("D_route", seed)
        model, saved = load_model(path)
        assert (saved["seed"], saved["variant"]) == (seed, "route")
        planner = LazyHybrid(V1Policy(r0_planner(seed, map_path, d)), model, index, lights, routes, seed=seed)
        executor = mpc_hold.make("H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time() - start
        values = stats(trace, d, rings)
        np.savez(output(name, seed), model="D_route", seed=seed, mode="HL", samples=16, executor="H2", set=name,
                 model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), T=d["T"], parent=d["parent"],
                 seconds=seconds, seconds_v1=planner.seconds_v1, seconds_tokens=planner.seconds_tokens,
                 seconds_model=planner.seconds_model, **{key: values[key] for key in METRICS})
        print(f"{name} {LAZY} {seed} H2: mean error {values['mean_error'].mean():.4f}, overlap "
              f"{values['overlap'].mean():.4f}, off map {values['off_map'].mean():.4f} ({seconds:.0f} s)", flush=True)


# ---------------------------------------------------------------- report and decision

def read(path, d):
    from experiments.round7_mpc import METRICS
    if not path.exists():
        raise SystemExit(f"Missing {path.name}; run dev first")
    with np.load(path) as z:
        np.testing.assert_array_equal(z["T"], d["T"])
        return {k: z[k].astype(float) for k in METRICS}


def agreement(lazy, g):
    """Share of clips whose every metric equals G's exactly, and within 1e-4."""
    keys = sorted(lazy)
    exact = np.all([lazy[k] == g[k] for k in keys], axis=0)
    close = np.all([np.abs(lazy[k] - g[k]) <= 1e-4 for k in keys], axis=0)
    return dict(clips=int(len(exact)), exact=float(exact.mean()), within_1e4=float(close.mean()),
                mean_error_difference=float(np.mean(lazy["mean_error"] - g["mean_error"])))


def report(name):
    from experiments.round6_report import cohorts
    from experiments.round65_calibrate import table
    from experiments.round8_mpc import ROWS, output as round8
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    d = load(name)
    g = cohorts(d)
    runs, agree = {}, {}
    for seed in SEEDS:
        runs["R1", seed] = read(round8(name, "H2", seed), d)
        runs[G, seed] = read(p2_output(name, "D_route", seed, "HS"), d)
        runs[LAZY, seed] = read(output(name, seed), d)
        agree[str(seed)] = agreement(runs[LAZY, seed], runs[G, seed])
    rows = []
    for pair in (("R1", LAZY), (G, LAZY)):
        rows += [[*pair, *row] for row in table(d, g, runs, ROWS, pair)]
    path = RESULTS/f"v2_p5_closed_{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "clips", "drives", "reference_value",
                    "candidate_value", "difference", "low", "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([*row[:2], row[2].replace(" ", "_"), *row[3:7], *(f"{v:.6f}" for v in row[7:12]), *row[12:]]
                    for row in rows)
    (RESULTS/f"v2_p5_agreement_{name}.json").write_text(json.dumps(agree, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        if row[2] == "all seeds":
            print(*row[:2], *row[3:7], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[7:]), sep=" | ")
    print("agreement with G:", json.dumps(agree))
    print("wrote", path.relative_to(REPO))


def decide():
    """P5b rule: lazy G becomes G's implementation if it meets the budget, the P2 margins in both
    cities, and its two-city mean error is within CLOSE of G's."""
    timed = json.loads(LATENCY.read_text(encoding="utf-8"))
    per_city = {}
    for name in DEVELOPMENT:
        path = RESULTS/f"v2_p5_closed_{name}.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path.name}; run report {name} first")
        with path.open(encoding="utf-8") as f:
            per_city[name] = {(r["cohort"], r["metric"]): r for r in csv.DictReader(f)
                              if r["reference"] == "R1" and r["seeds"] == "all_seeds"}
    errors = {n: float(per_city[n]["all", "mean_error"]["candidate_value"]) for n in DEVELOPMENT}
    lazy_error = float(np.mean(list(errors.values())))
    g_error = json.loads(SELECTION.read_text(encoding="utf-8"))["candidates"][G]["two_city_mean"]
    checks = dict(budget=timed["G_lazy"]["median"] <= timed["budget_ms"],
                  margins={n: qualifies(per_city[n]) for n in DEVELOPMENT},
                  close_to_G=abs(lazy_error - g_error) <= CLOSE)
    passed = checks["budget"] and checks["close_to_G"] and all(all(c.values()) for c in checks["margins"].values())
    record = dict(rule=f"docs/v2_dev.md, P5b: lazy G's median planning time at most the P5 budget, the P2 margins "
                       f"against R1 in both cities ({MARGINS}), and its two-city mean error within {CLOSE} m of G's",
                  budget_ms=timed["budget_ms"], lazy_median_ms=timed["G_lazy"]["median"],
                  lazy_p99_ms=timed["G_lazy"]["p99"], mean_error=errors, two_city_mean=lazy_error,
                  G_two_city_mean=g_error, recipe=chosen_recipe(), checks=checks,
                  decision="lazy G is G's implementation" if passed else "G keeps its frozen implementation")
    if DECISION.exists() and json.loads(DECISION.read_text(encoding="utf-8"))["decision"] != record["decision"]:
        raise SystemExit(f"{DECISION.name} exists with another decision")
    DECISION.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "time":
        timing(Path(rest[0]))
    elif command == "dev":
        dev(Path(rest[0]), rest[1], int(rest[2]) if len(rest) > 2 else 1)
    elif command == "report":
        report(rest[0])
    elif command == "decide":
        decide()
    else:
        raise SystemExit(__doc__)
