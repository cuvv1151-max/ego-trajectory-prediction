"""P2: Pittsburgh data, development replays, reports and the two written choices (docs/v2_dev.md).

    python -m experiments.v2_p2_dev data ARCHIVE MAP [JOBS]
    python -m experiments.v2_p2_dev open SET
    python -m experiments.v2_p2_dev dev MAP SET STAGE [JOBS]
    python -m experiments.v2_p2_dev report SET STAGE
    python -m experiments.v2_p2_dev choose-data
    python -m experiments.v2_p2_dev choose
    python -m experiments.v2_p2_dev choose-gate
    python -m experiments.v2_p2_dev choose-hybrid

data: builds the Pittsburgh training parts pit0 to pit3 from ARCHIVE (experiments/v2_pittsburgh.py),
their routes (experiments/v2_routes.py) and samples (experiments/v2_cache.py) with the Pittsburgh
MAP, JOBS parts side by side (default 2). Finished steps are skipped.

open: open-loop scores of every P2 model, and of the P1 route models as recipe A0, on a
development SET (boston or singapore). Diagnostic only; nothing is chosen from it.

dev: closed-loop replays with the hold-rule MPC H2 on a development SET. STAGE data replays the
regression models A1 to A3 (A0's replays are P1's); STAGE heads replays D_route and D_free, each
planning with one sample (D1) and with the medoid of sixteen (D16); STAGE gate (P2c) replays the
D_route models with go thresholds of 0.5, 0.75 and 0.9 (T50, T75, T90); STAGE hybrid (P2d)
replays the D_route models with R0's planner deciding starts below 2/3 m/s (HG) or planning
there (HS). Replays are never overwritten.

report: the round 8 rows against R1, and against the recipe A0 (STAGE data), the regression model
of the chosen recipe (STAGES heads, gate and hybrid) or D_route D16 (STAGES gate and hybrid).
STAGE heads adds route against route-free and D16 against D1; STAGE gate adds the thresholds
against one another, and STAGE hybrid HS against HG. All with the paired drive bootstrap.

choose-data: the P2a rule; writes results/v2_p2a_choice.json. choose: the P2 rule for G on the
P2b candidates; writes results/v2_p2_selection.json. choose-gate: the same rule on the P2c
candidates; writes results/v2_p2c_selection.json. choose-hybrid: the same rule on the P2d
candidates; writes results/v2_p2d_selection.json. Every rule is written in docs/v2_dev.md before
the replays it judges.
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
GATE_SELECTION = RESULTS/"v2_p2c_selection.json"
HYBRID_SELECTION = RESULTS/"v2_p2d_selection.json"
STAGES = ("data", "heads", "gate", "hybrid")
GATES = {"T50": .5, "T75": .75, "T90": .9}  # P2c go thresholds, fixed before any P2c replay
HYBRIDS = {"HG": "gate", "HS": "switch"}  # P2d: R0's planner decides starts (HG) or plans (HS) below 2/3 m/s
CANDIDATES = tuple(f"{model} D{k}" for model in ("D_route", "D_free") for k in SAMPLES)
GATE_CANDIDATES = tuple(f"D_route {t}" for t in GATES)
HYBRID_CANDIDATES = tuple(f"D_route {h}" for h in HYBRIDS)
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


def label(model, mode=None):
    return model if mode is None else f"{model} {mode}"


def planning(mode):
    """V2Planner settings for a way of planning: None for regression models, D1 and D16 for one
    sample or the medoid of sixteen, T50, T75 and T90 for sixteen samples with a go threshold, HG
    and HS for sixteen samples with R0's planner (the hybrid itself is built in replay)."""
    if mode is None:
        return dict()
    if mode in HYBRIDS:
        return dict(samples=16)
    if mode in GATES:
        return dict(samples=16, gate=GATES[mode])
    return dict(samples=int(mode[1:]))


def jobs_for(stage):
    """(model, seed, mode) per replay of a stage."""
    if stage == "data":
        return [(m, s, None) for m in ("A1", "A2", "A3") for s in SEEDS]
    if stage == "gate":
        return [("D_route", s, t) for s in SEEDS for t in GATES]
    if stage == "hybrid":
        return [("D_route", s, h) for s in SEEDS for h in HYBRIDS]
    return [(m, s, f"D{k}") for m in ("D_route", "D_free") for s in SEEDS for k in SAMPLES]


def output(name, model, seed, mode=None):
    if model == "A0":
        return REPLAYS/f"p1_route_{seed}_H2_{name}.npz"
    return REPLAYS/f"p2_{model}_{seed}_{mode or 'plan'}_H2_{name}.npz"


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


def r0_planner(seed, map_path, d):
    """R0's planner, v1's calibrated fixed switch, exactly as R1 replays it (experiments/round8_mpc.py)."""
    from experiments.round65_calibrate import policy
    p = policy(seed, map_path, "calibrated")
    assert set(p.gate["drives"]).isdisjoint(d["parent"])
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    return p


def replay(map_path, name, todo, threads=None):
    from experiments.round8_mpc import CONFIG
    from experiments.round7_mpc import METRICS
    from experiments.v2_dev_replay import index_for
    from src.datasets.scene_context import Lights
    from src.evaluation.replay import stats
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import run_v2
    from src.simulation.runner_v2 import V1Policy
    from src.simulation.v2_policy import HybridPlanner, V2Planner, load_model
    if threads:
        torch.set_num_threads(threads)
    d = load(name)
    layers, index = index_for(map_path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    for model_name, seed, mode in todo:
        path = model_path(model_name, seed)
        model, saved = load_model(path)
        variant = MODELS[model_name][1]
        assert (saved["seed"], saved["variant"]) == (seed, variant)
        settings = planning(mode)
        planner = V2Planner(model, index, lights, routes if variant == "route" else None, seed=seed, **settings)
        if mode in HYBRIDS:
            planner = HybridPlanner(V1Policy(r0_planner(seed, map_path, d)), planner, HYBRIDS[mode])
        executor = mpc_hold.make("H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time() - start
        values = stats(trace, d, rings)
        np.savez(output(name, model_name, seed, mode), model=model_name, seed=seed, mode=mode or "plan",
                 samples=settings.get("samples", 0), gate=settings.get("gate", -1.), executor="H2",
                 set=name, model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), T=d["T"],
                 parent=d["parent"], seconds=seconds, seconds_tokens=planner.seconds_tokens,
                 seconds_model=planner.seconds_model, seconds_v1=getattr(planner, "seconds_v1", 0.),
                 **{key: values[key] for key in METRICS})
        print(f"{name} {label(model_name, mode)} {seed} H2: mean error {values['mean_error'].mean():.4f}, "
              f"overlap {values['overlap'].mean():.4f}, off map {values['off_map'].mean():.4f} ({seconds:.0f} s)",
              flush=True)


# ---------------------------------------------------------------- open loop

def open_loop(name):
    from experiments.v2_eval_open import FIELDS, scores
    from src.models.v2_diffusion import choose, gated, sample_rows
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
                plans = {label(model_name, f"D{k}"): choose(many[:, :k]) for k in SAMPLES}
                if model_name == "D_route":
                    plans.update({label(model_name, t): gated(many, samples["speed"], g) for t, g in GATES.items()})
            for key, plan in plans.items():
                record["systems"][f"{key} {seed}"] = scores(plan, samples, held, start, covered)
                print(name, key, seed, record["systems"][f"{key} {seed}"], flush=True)
    path = RESULTS/f"v2_p2_open_{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(REPO))


# ---------------------------------------------------------------- choices and reports

def mean_error(name, model, mode=None):
    """Mean replay error over clips, then over seeds."""
    values = []
    for seed in SEEDS:
        path = output(name, model, seed, mode)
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
    if stage == "data":
        models = [("A0", None), ("A1", None), ("A2", None), ("A3", None)]
    elif stage == "heads":
        models = [(chosen_recipe(), None)] + [(m, f"D{k}") for m in ("D_route", "D_free") for k in SAMPLES]
    elif stage == "gate":
        models = [(chosen_recipe(), None), ("D_route", "D16")] + [("D_route", t) for t in GATES]
    else:
        models = [(chosen_recipe(), None), ("D_route", "D16")] + [("D_route", h) for h in HYBRIDS]
    for seed in SEEDS:
        out["R1", seed] = read(round8(name, "H2", seed))
        for model, mode in models:
            out[label(model, mode), seed] = read(output(name, model, seed, mode))
    return out


def pairs(stage):
    if stage == "data":
        return [("R1", r) for r in RECIPES] + [("A0", r) for r in ("A1", "A2", "A3")]
    recipe = chosen_recipe()
    if stage in ("gate", "hybrid"):
        chosen = GATE_CANDIDATES if stage == "gate" else HYBRID_CANDIDATES
        last = list(zip(chosen[:-1], chosen[1:])) if stage == "gate" else [(chosen[1], chosen[0])]
        return ([("R1", c) for c in chosen] + [("D_route D16", c) for c in chosen] +
                [(recipe, c) for c in chosen] + last)
    return ([("R1", c) for c in CANDIDATES] + [(recipe, c) for c in CANDIDATES] +
            [(f"D_free D{k}", f"D_route D{k}") for k in SAMPLES] +
            [(f"{m} D1", f"{m} D16") for m in ("D_route", "D_free")])


def report_path(name, stage):
    return RESULTS/f"v2_p2{dict(data='a', heads='b', gate='c', hybrid='d')[stage]}_closed_{name}.csv"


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


def against_r1(name, stage="heads"):
    """{candidate: {(cohort, metric): row}} for the all-seed rows against R1 in one city's report."""
    path = report_path(name, stage)
    if not path.exists():
        raise SystemExit(f"Missing {path.name}; run report {name} {stage} first")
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


def choose(stage="heads"):
    """P2 rule for G: lowest two-city mean error among candidates within R1's margins in both cities.

    stage heads judges the P2b candidates, gate the P2c and hybrid the P2d candidates, each with
    its own record."""
    per_city = {name: against_r1(name, stage) for name in DEVELOPMENT}
    phase, candidates, selection = dict(heads=("P2b", CANDIDATES, SELECTION),
                                        gate=("P2c", GATE_CANDIDATES, GATE_SELECTION),
                                        hybrid=("P2d", HYBRID_CANDIDATES, HYBRID_SELECTION))[stage]
    record = dict(rule=f"docs/v2_dev.md, {phase}: against R1 with H2, pooled over seeds, in both cities: overlap "
                       "estimate <= +0.5 pp, map departure estimate <= +0.5 pp, upper bound of 2 m crossings on "
                       "holds <= +1.5 pp; among those, the lowest mean error averaged over the two cities",
                  recipe=chosen_recipe(), candidates={}, qualifying=[], chosen=None)
    if stage == "gate":
        record["gates"] = GATES
    if stage == "hybrid":
        record["hybrids"] = HYBRIDS
    for candidate in candidates:
        checks = {name: qualifies(per_city[name][candidate]) for name in DEVELOPMENT}
        errors = {name: float(per_city[name][candidate]["all", "mean_error"]["candidate_value"]) for name in DEVELOPMENT}
        record["candidates"][candidate] = dict(checks=checks, mean_error=errors, two_city_mean=float(np.mean(list(errors.values()))))
        if all(all(c.values()) for c in checks.values()):
            record["qualifying"].append(candidate)
    if record["qualifying"]:
        record["chosen"] = min(record["qualifying"], key=lambda c: record["candidates"][c]["two_city_mean"])
    if selection.exists() and json.loads(selection.read_text())["chosen"] != record["chosen"]:
        raise SystemExit(f"{selection.name} exists with another choice")
    selection.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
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
    elif command == "choose-gate":
        choose("gate")
    elif command == "choose-hybrid":
        choose("hybrid")
    else:
        raise SystemExit(__doc__)
