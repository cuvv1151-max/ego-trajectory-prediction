"""P2: Pittsburgh data, development replays, reports and the two written choices (docs/v2_dev.md).

    python -m experiments.v2_p2_dev data ARCHIVE MAP [JOBS]
    python -m experiments.v2_p2_dev open SET
    python -m experiments.v2_p2_dev dev MAP SET STAGE [JOBS]
    python -m experiments.v2_p2_dev report SET STAGE
    python -m experiments.v2_p2_dev choose-data
    python -m experiments.v2_p2_dev choose

data: builds the Pittsburgh training parts pit0 to pit3 from ARCHIVE (experiments/v2_pittsburgh.py),
their routes (experiments/v2_routes.py) and samples (experiments/v2_cache.py) with the Pittsburgh
MAP, JOBS parts side by side (default 2). Finished steps are skipped.

open: open-loop scores of every P2 model, and of the P1 route models as recipe A0, on a
development SET (boston or singapore). Diagnostic only; nothing is chosen from it.

dev: closed-loop replays with the hold-rule MPC H2 on a development SET. STAGE data replays the
regression models A1 to A3 (A0's replays are P1's); STAGE heads replays D_route and D_free, each
planning with one sample (D1) and with the medoid of sixteen (D16). Replays are never overwritten.

report: the round 8 rows against R1, and against the recipe A0 (STAGE data) or against the
regression model of the chosen recipe (STAGE heads), plus route against route-free and D16
against D1 for STAGE heads, with the paired drive bootstrap.

choose-data: the P2a rule; writes results/v2_p2a_choice.json. choose: the P2 rule for G; writes
results/v2_p2_selection.json. Both rules are written in docs/v2_dev.md before any P2 result.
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
import torch

from experiments.v2_data import DEVELOPMENT, FOLDER, PITTSBURGH, REPO, check_map, city, load, read_routes, routes_path, signals
from experiments.v2_p2_train import CHOICE, MODELS, RECIPES, SAMPLES
from experiments.v2_train import SEEDS

REPLAYS = FOLDER/"replays"
RESULTS = REPO/"results"
SELECTION = RESULTS/"v2_p2_selection.json"
STAGES = ("data", "heads")
CANDIDATES = tuple(f"{model} D{k}" for model in ("D_route", "D_free") for k in SAMPLES)
TIE = .01  # P2a: within this many metres of the lowest error, the simpler recipe goes
MARGINS = dict(overlap=.005, off_map=.005, hold_departure_high=.015)  # P2 rule against R1, in both cities


# ---------------------------------------------------------------- Pittsburgh data

def prepare_part(part, archive, map_path):
    from experiments import v2_cache, v2_routes
    from experiments.v2_pittsburgh import prepare
    prepare(part, archive)
    if not routes_path(part).exists():
        v2_routes.main(map_path, part, archive)
    if not (FOLDER/f"samples_{part}.npz").exists():
        v2_cache.main(map_path, part)
    return part


def data(archive, map_path, jobs=2):
    from experiments.v2_cache import segment_table
    from src.datasets.route import read_groups
    from src.datasets.scene_context import MapIndex
    from src.features.hdmap import read_map
    check_map(map_path, "pittsburgh")
    FOLDER.mkdir(parents=True, exist_ok=True)
    # The city's segment table is written once here, so parallel parts never race to write it.
    segment_table(MapIndex.build(read_map(map_path)[0], read_groups(map_path)), "pit0")
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(prepare_part, p, archive, map_path) for p in PITTSBURGH]):
            print(future.result(), "done", flush=True)


# ---------------------------------------------------------------- models and replays

def model_path(model, seed):
    return FOLDER/(f"p1_route_{seed}.pt" if model == "A0" else f"p2_{model}_{seed}.pt")


def label(model, k=None):
    return model if k is None else f"{model} D{k}"


def jobs_for(stage):
    """(model, seed, samples) per replay of a stage; samples is None for regression models."""
    if stage == "data":
        return [(m, s, None) for m in ("A1", "A2", "A3") for s in SEEDS]
    return [(m, s, k) for m in ("D_route", "D_free") for s in SEEDS for k in SAMPLES]


def output(name, model, seed, k=None):
    if model == "A0":
        return REPLAYS/f"p1_route_{seed}_H2_{name}.npz"
    return REPLAYS/f"p2_{model}_{seed}_{'plan' if k is None else f'D{k}'}_H2_{name}.npz"


def dev(map_path, name, stage, jobs=1):
    if name not in DEVELOPMENT or stage not in STAGES:
        raise SystemExit(f"SET must be one of {DEVELOPMENT} and STAGE one of {STAGES}")
    check_map(map_path, city(name))
    todo = [job for job in jobs_for(stage) if not output(name, *job).exists()]
    if not todo:
        print(name, stage, "already complete", flush=True)
        return
    missing = sorted({model_path(m, s).name for m, s, _ in todo if not model_path(m, s).exists()})
    if missing:
        raise SystemExit(f"Missing models: {', '.join(missing)}")
    REPLAYS.mkdir(parents=True, exist_ok=True)
    if jobs <= 1:
        replay(map_path, name, todo)
        return
    threads = max(1, (os.cpu_count() or 1)//jobs)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(replay, map_path, name, [job], threads) for job in todo]):
            future.result()


def replay(map_path, name, todo, threads=None):
    from experiments.round8_mpc import CONFIG
    from experiments.round7_mpc import METRICS
    from experiments.v2_dev_replay import index_for
    from src.datasets.scene_context import Lights
    from src.evaluation.replay import stats
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import run_v2
    from src.simulation.v2_policy import V2Planner, load_model
    if threads:
        torch.set_num_threads(threads)
    d = load(name)
    layers, index = index_for(map_path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    for model_name, seed, k in todo:
        path = model_path(model_name, seed)
        model, saved = load_model(path)
        variant = MODELS[model_name][1]
        assert (saved["seed"], saved["variant"]) == (seed, variant)
        planner = V2Planner(model, index, lights, routes if variant == "route" else None,
                            samples=k or 1, seed=seed)
        executor = mpc_hold.make("H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time() - start
        values = stats(trace, d, rings)
        np.savez(output(name, model_name, seed, k), model=model_name, seed=seed, samples=k or 0, executor="H2",
                 set=name, model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), T=d["T"],
                 parent=d["parent"], seconds=seconds, seconds_tokens=planner.seconds_tokens,
                 seconds_model=planner.seconds_model, **{key: values[key] for key in METRICS})
        print(f"{name} {label(model_name, k)} {seed} H2: mean error {values['mean_error'].mean():.4f}, "
              f"overlap {values['overlap'].mean():.4f}, off map {values['off_map'].mean():.4f} ({seconds:.0f} s)",
              flush=True)


# ---------------------------------------------------------------- open loop

def open_loop(name):
    from experiments.v2_eval_open import FIELDS, scores
    from src.models.v2_diffusion import choose, sample_rows
    from src.models.v2_planner import predict, segment_table
    from src.simulation.v2_policy import load_model
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    table = segment_table(FOLDER/f"segments_{city(name)}.npz")
    with np.load(FOLDER/f"samples_{name}.npz") as z:
        if str(z["segments_sha256"]) != table.sha256:
            raise SystemExit("Samples were built with another lane segment table")
        samples = {k: z[k] for k in FIELDS + ("T",)}
    with np.load(routes_path(name)) as z:
        np.testing.assert_array_equal(z["T"], samples["T"])
        covered = z["covered"]
    final = np.linalg.norm(samples["target"][:, -1], axis=1)
    held, start = final < .5, (samples["speed"] < .1) & (final >= 2)
    record = dict(set=name, samples=int(len(final)), held=int(held.sum()), starts=int(start.sum()), systems={})
    keys_at = lambda seed: list(zip([seed]*len(final), samples["clip"].tolist(), samples["tick"].tolist()))
    for model_name in ("A0", "A1", "A2", "A3", "D_route", "D_free"):
        for seed in SEEDS:
            path = model_path(model_name, seed)
            if not path.exists():
                continue
            model, saved = load_model(path)
            route = saved["variant"] == "route"
            if saved.get("head", "regression") == "regression":
                plans = {label(model_name): predict(model, samples, table, route)}
            else:
                many = sample_rows(model, samples, table, route, keys_at(seed), max(SAMPLES))
                plans = {label(model_name, k): choose(many[:, :k]) for k in SAMPLES}
            for key, plan in plans.items():
                record["systems"][f"{key} {seed}"] = scores(plan, samples, held, start, covered)
                print(name, key, seed, record["systems"][f"{key} {seed}"], flush=True)
    path = RESULTS/f"v2_p2_open_{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(REPO))


# ---------------------------------------------------------------- choices and reports

def mean_error(name, model, k=None):
    """Mean replay error over clips, then over seeds."""
    values = []
    for seed in SEEDS:
        path = output(name, model, seed, k)
        if not path.exists():
            raise SystemExit(f"Missing {path.name}; run dev first")
        with np.load(path) as z:
            values.append(float(z["mean_error"].mean()))
    return float(np.mean(values))


def choose_data():
    """P2a rule: lowest mean error averaged over the two cities; a simpler recipe within TIE goes first."""
    errors = {r: {c: mean_error(c, r) for c in DEVELOPMENT} for r in RECIPES}
    average = {r: float(np.mean(list(v.values()))) for r, v in errors.items()}
    lowest = min(average.values())
    chosen = next(r for r in RECIPES if average[r] <= lowest + TIE)
    record = dict(rule="docs/v2_dev.md, P2a: lowest H2 replay mean error averaged over Boston and Singapore "
                       f"development; the first recipe in the order A0, A1, A2, A3 within {TIE} m of the lowest goes",
                  recipes=RECIPES, mean_error=errors, two_city_mean=average, chosen=chosen)
    if CHOICE.exists() and json.loads(CHOICE.read_text())["chosen"] != chosen:
        raise SystemExit(f"{CHOICE.name} exists with another choice")
    CHOICE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


def chosen_recipe():
    if not CHOICE.exists():
        raise SystemExit("Run choose-data first")
    return json.loads(CHOICE.read_text())["chosen"]


def runs(name, d, stage):
    from experiments.round7_mpc import METRICS
    from experiments.round8_mpc import output as round8

    def read(path):
        if not path.exists():
            raise SystemExit(f"Missing {path.name}; run dev first")
        with np.load(path) as z:
            np.testing.assert_array_equal(z["T"], d["T"])
            return {k: z[k].astype(float) for k in METRICS}
    out = {}
    models = [("A0", None), ("A1", None), ("A2", None), ("A3", None)] if stage == "data" else \
        [(chosen_recipe(), None)] + [(m, k) for m in ("D_route", "D_free") for k in SAMPLES]
    for seed in SEEDS:
        out["R1", seed] = read(round8(name, "H2", seed))
        for model, k in models:
            out[label(model, k), seed] = read(output(name, model, seed, k))
    return out


def pairs(stage):
    if stage == "data":
        return [("R1", r) for r in RECIPES] + [("A0", r) for r in ("A1", "A2", "A3")]
    recipe = chosen_recipe()
    return ([("R1", c) for c in CANDIDATES] + [(recipe, c) for c in CANDIDATES] +
            [(f"D_free D{k}", f"D_route D{k}") for k in SAMPLES] +
            [(f"{m} D1", f"{m} D16") for m in ("D_route", "D_free")])


def report_path(name, stage):
    return RESULTS/f"v2_p2{'a' if stage == 'data' else 'b'}_closed_{name}.csv"


def report(name, stage):
    from experiments.round6_report import cohorts
    from experiments.round65_calibrate import table
    from experiments.round8_mpc import ROWS
    if name not in DEVELOPMENT or stage not in STAGES:
        raise SystemExit(f"SET must be one of {DEVELOPMENT} and STAGE one of {STAGES}")
    d = load(name)
    g = cohorts(d)
    r = runs(name, d, stage)
    rows = []
    for reference, candidate in pairs(stage):
        rows += [[reference, candidate, *row] for row in table(d, g, r, ROWS, (reference, candidate))]
    path = report_path(name, stage)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "clips", "drives", "reference_value",
                    "candidate_value", "difference", "low", "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([*row[:2], row[2].replace(" ", "_"), *row[3:7], *(f"{v:.6f}" for v in row[7:12]), *row[12:]]
                    for row in rows)
    for row in rows:
        if row[2] == "all seeds":
            print(*row[:2], *row[3:7], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[7:]), sep=" | ")
    print("wrote", path.relative_to(REPO))


def against_r1(name):
    """{candidate: {(cohort, metric): row}} for the all-seed rows against R1 in one city's P2b report."""
    path = report_path(name, "heads")
    if not path.exists():
        raise SystemExit(f"Missing {path.name}; run report {name} heads first")
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["reference"] == "R1" and row["seeds"] == "all_seeds":
                out.setdefault(row["candidate"], {})[row["cohort"], row["metric"]] = row
    return out


def qualifies(rows):
    checks = dict(overlap=float(rows["all", "overlap"]["difference"]) <= MARGINS["overlap"],
                  off_map=float(rows["all", "off_map"]["difference"]) <= MARGINS["off_map"],
                  hold_departure=float(rows["hold", "reaches_2m"]["high"]) <= MARGINS["hold_departure_high"])
    return checks


def choose():
    """P2 rule for G: lowest two-city mean error among candidates within R1's margins in both cities."""
    per_city = {name: against_r1(name) for name in DEVELOPMENT}
    record = dict(rule="docs/v2_dev.md, P2b: against R1 with H2, pooled over seeds, in both cities: overlap "
                       "estimate <= +0.5 pp, map departure estimate <= +0.5 pp, upper bound of 2 m crossings on "
                       "holds <= +1.5 pp; among those, the lowest mean error averaged over the two cities",
                  recipe=chosen_recipe(), candidates={}, qualifying=[], chosen=None)
    for candidate in CANDIDATES:
        checks = {name: qualifies(per_city[name][candidate]) for name in DEVELOPMENT}
        errors = {name: float(per_city[name][candidate]["all", "mean_error"]["candidate_value"]) for name in DEVELOPMENT}
        record["candidates"][candidate] = dict(checks=checks, mean_error=errors, two_city_mean=float(np.mean(list(errors.values()))))
        if all(all(c.values()) for c in checks.values()):
            record["qualifying"].append(candidate)
    if record["qualifying"]:
        record["chosen"] = min(record["qualifying"], key=lambda c: record["candidates"][c]["two_city_mean"])
    if SELECTION.exists() and json.loads(SELECTION.read_text())["chosen"] != record["chosen"]:
        raise SystemExit(f"{SELECTION.name} exists with another choice")
    SELECTION.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "data":
        data(Path(rest[0]), Path(rest[1]), int(rest[2]) if len(rest) > 2 else 2)
    elif command == "open":
        open_loop(rest[0])
    elif command == "dev":
        dev(Path(rest[0]), rest[1], rest[2], int(rest[3]) if len(rest) > 3 else 1)
    elif command == "report":
        report(rest[0], rest[1])
    elif command == "choose-data":
        choose_data()
    elif command == "choose":
        choose()
    else:
        raise SystemExit(__doc__)
