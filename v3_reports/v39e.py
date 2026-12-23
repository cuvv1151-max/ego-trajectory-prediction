"""V3.9e. Map attention against temporal attention on development drives (docs/v39e.md).

    python -m v3_reports.v39e open
    python -m v3_reports.v39e replay CITY MAP [--smoke]
    python -m v3_reports.v39e time BOSTON_MAP
    python -m v3_reports.v39e report

open: the V3.9d validation metrics beside V3.3 attention's (results/v39e_open.csv).
replay: map attention for seeds 17, 37 and 73 on one development city, with the V3.3 replay
planner (R0 below 2/3 m/s, 16-draw medoid above, H2), on CPU. Resumable; --smoke writes nothing.
time: planning time per clip for both models, seed 17, 100 Boston clips (descriptive).
report: paired rows, run summaries, subgroups and the decision under the registered rule.
"""
import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from v3.prepare import ROOT, OUT

DIGEST = "43a0b725f2680810101dc5ab5327dddfccebed64d03640e781ac44b7714daaa3"  # V3.9d results, from the server log
MODE, REFERENCE = "map_attention", "attention"
SEEDS = (17, 37, 73)
CITIES = ("boston", "singapore")
FOLDER = OUT/"v39e"
RUNS = FOLDER/"replays"
REFERENCE_RUNS = OUT/"replays"
MARGIN = .005  # m: the two-city mean error must fall by more than this
DRAWS, RNG = 5000, 39
RESULTS = ROOT/"results"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(root=ROOT):
    """The fetched V3.9d results ZIP with the registered digest."""
    found = [Path(p) for p in sorted(glob.glob(str(root/"artifacts/v3/v39d/**/v39d_results.zip"), recursive=True))]
    for path in found:
        if sha(path) == DIGEST:
            with ZipFile(path) as z:
                names = sorted(z.namelist())
                require(names == sorted(f"{MODE}_{s}/{f}" for s in SEEDS for f in ("metrics.json", "model.pt"))
                        and z.testzip() is None, "Corrupt or incomplete V3.9d results")
            return path
    raise SystemExit("No v39d_results.zip with the registered digest under artifacts/v3/v39d; run Run-V39d.cmd fetch")


def map_models():
    """(key, reader) for the V3.9d models: reader(z, seed) -> (model, row) with V3.3's checks."""
    from v3.evaluate import read_model
    from v39.package import verify_bundle
    from v39.train import bind, factory
    key = verify_bundle()
    read = bind(read_model, factory=factory)
    return key, lambda z, seed: read(z, MODE, seed, key)


# ---------------------------------------------------------------- open loop

def open_loop():
    with ZipFile(archive()) as z:
        key, read = map_models()
        rows = [read(z, seed)[1] for seed in SEEDS]
    with (RESULTS/"v33_open.csv").open(encoding="utf8") as f:
        reference = [r for r in csv.DictReader(f) if r["mode"] == REFERENCE]
    require(sorted(int(r["seed"]) for r in reference) == list(SEEDS), "V3.3 attention rows")
    fields = list(rows[0])
    path = RESULTS/"v39e_open.csv"
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows([{k: r[k] for k in fields} for r in reference])
        w.writerows(rows)
    print("columns: val_loss ade1 fde1 ade16 fde16 oracle16", flush=True)
    for mode, group in ((REFERENCE, reference), (MODE, rows)):
        a = np.array([[float(r[k]) for k in ("val_loss", "ade1", "fde1", "ade16", "fde16", "oracle16")] for r in group])
        print(mode, "mean", a.mean(0).round(4), "sd", a.std(0, ddof=1).round(4), flush=True)
    print("wrote", path.relative_to(ROOT), "inputs", key, flush=True)
    for name in CITIES:  # the report's subgroups, built now so that any input problem shows before replays
        tokens, labels = groups(name)
        print(name, len(tokens), "clips;", "; ".join(
            f"{kind}: " + ", ".join(f"{v} {int((values == v).sum())}" for v in sorted(set(values.tolist())))
            for kind, values in labels.items()), flush=True)


# ---------------------------------------------------------------- replays

def context(name, path, smoke=False):
    from experiments.v2_data import DEVELOPMENT, check_map, load, read_routes, signals
    from experiments.v2_dev_replay import index_for
    from src.datasets.scene_context import Lights
    from src.models import mpc
    from src.simulation.runner_v2 import FRAMES
    require(name in DEVELOPMENT, "Unexpected city")
    check_map(path, name)
    d = load(name)
    layers, index = index_for(path, name)
    rings = list(layers[1].values()) + layers[2]
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    if smoke:
        n = 4
        offsets = d["offsets"][:n*FRAMES + 1]
        d = dict(poses=d["poses"][:n], times=d["times"][:n], T=d["T"][:n], parent=d["parent"][:n],
                 boxes=d["boxes"][:offsets[-1]], offsets=offsets)
        routes = routes[:n]
    return d, index, rings, mpc.Drivable(rings), lights, routes


def simulate(d, index, rings, area, lights, routes, model, r0, seed, cache=None, identity=None, label=""):
    """One six-second replay of the V3.3 planner with model; returns (metrics, seconds, planner)."""
    from experiments.round7_mpc import METRICS
    from experiments.round8_mpc import CONFIG
    from src.evaluation.replay import stats
    from src.models import mpc_hold
    from src.simulation.runner_v2 import REPLAN, TICKS, V1Policy, run_v2
    from src.simulation.v2_lazy import LazyHybrid
    from v3.checkpoint import checkpoint
    planner = LazyHybrid(V1Policy(r0), model, index, lights, routes, seed=seed)
    executor = mpc_hold.make("H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
    if cache is not None:
        executor = checkpoint(planner, executor, cache, identity)
    start = perf_counter()

    def progress(state, ctx, plan, tick):
        print(label, "planning step", tick//REPLAN + 1, "of", len(range(0, TICKS, REPLAN)),
              round(perf_counter() - start, 1), "s", flush=True)
        return plan
    trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"],
                   on_plan=progress)
    seconds = perf_counter() - start
    values = stats(trace, d, rings)
    return {k: values[k] for k in METRICS}, seconds, planner


def run_path(name, seed):
    return RUNS/f"{name}_{MODE}_{seed}.npz"


def check_run(path, d, weights, key):
    from experiments.round7_mpc import METRICS
    with np.load(path) as z:
        for field in ("T", "parent"):
            np.testing.assert_array_equal(z[field], d[field])
        require(str(z["weights"]) == weights and str(z["inputs"]) == key, f"Fingerprint mismatch in {path.name}")
        require(all(z[k].shape == d["T"].shape and np.isfinite(z[k]).all() for k in METRICS), f"Invalid {path.name}")
        return {k: z[k].astype(float) for k in METRICS}


def replay(name, path, smoke=False):
    import torch
    from experiments.round8_mpc import CONFIG
    from experiments.v2_p2_dev import r0_planner
    from src.simulation.runner_v2 import TICKS
    from v3.checkpoint import key_for
    from v3.prepare import digest
    torch.set_num_threads(2)
    d, index, rings, area, lights, routes = context(name, path, smoke)
    with ZipFile(archive()) as z:
        key, read = map_models()
        source = key_for(key, digest(path), str(CONFIG), torch.__version__, np.__version__, d["T"], d["poses"],
                         d["times"], d["offsets"], d["boxes"],
                         *[digest(p) for base in ("src", "experiments", "v3", "v39")
                           for p in sorted((ROOT/base).rglob("*.py"))], digest(Path(__file__)))
        RUNS.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            if smoke and seed != SEEDS[0]:
                continue
            model, row = read(z, seed)
            out = run_path(name, seed)
            if not smoke and out.exists():
                check_run(out, d, row["weights"], key)
                print("Verified existing", out.name, flush=True)
                continue
            print("Starting", name, MODE, seed, len(d["T"]), "clips", flush=True)
            cache = None if smoke else FOLDER/"steps"/out.stem
            values, seconds, planner = simulate(d, index, rings, area, lights, routes, model,
                                                r0_planner(seed, path, d), seed, cache,
                                                None if smoke else key_for(source, row["weights"]),
                                                f"{name} {MODE} {seed}")
            if smoke:
                require(planner.seconds_model > 0, "No diffusion call in smoke")
                print("Smoke", name, seed, {k: round(float(v.mean()), 4) for k, v in values.items()}, flush=True)
                continue
            with TemporaryDirectory(dir=RUNS) as tmp:
                stage = Path(tmp)/out.name
                np.savez(stage, T=d["T"], parent=d["parent"], weights=row["weights"], inputs=key, seconds=seconds,
                         seconds_v1=planner.seconds_v1, seconds_tokens=planner.seconds_tokens,
                         seconds_model=planner.seconds_model, **values)
                if sys.platform == "win32":
                    stage.rename(out)
                else:
                    out.hardlink_to(stage)
            for prefix in ("draw", "control"):
                for tick in range(TICKS):
                    (cache/f"{prefix}{tick}.npz").unlink(missing_ok=True)
            print(name, MODE, seed, len(d["T"]), "clips", round(seconds, 1), "s", flush=True)


def timing(path, count=100):
    """Planning time per clip, after three warm-up clips, for both models at seed 17."""
    import os
    import platform
    import torch
    from experiments.round8_mpc import CONFIG
    from experiments.v2_latency import THREADS, WARMUP, Shifted, measure, summary
    from experiments.v2_p2_dev import r0_planner
    from src.models import mpc_hold
    from src.simulation.runner_v2 import V1Policy
    from src.simulation.v2_lazy import LazyHybrid
    from v3.evaluate import audit, read_model
    torch.set_num_threads(THREADS)
    d, index, rings, area, lights, routes = context("boston", path)
    clips = np.sort(np.random.default_rng(0).choice(len(d["T"]), WARMUP + count, replace=False))
    seed = SEEDS[0]
    _, reference_key = audit()
    with ZipFile(OUT/"v32_results.zip") as z:
        attention, _ = read_model(z, REFERENCE, seed, reference_key)
    with ZipFile(archive()) as z:
        _, read = map_models()
        mapped, _ = read(z, seed)
    r0 = r0_planner(seed, path, d)

    def fresh(model):
        def make(i, single):
            r0.variant, r0.active, r0.world, r0.weights = "switch", [], [], []
            return LazyHybrid(V1Policy(r0), model, index, Shifted(lights, i), [routes[i]], seed=seed)
        return make
    executor = lambda single: mpc_hold.make("H2", area, mpc_hold.Traffic(single["boxes"], single["offsets"],
                                                                          single["times"]), CONFIG)
    start = perf_counter()
    calls = measure(d, clips, {REFERENCE: fresh(attention), MODE: fresh(mapped)}, executor)
    record = dict(set="boston", clips=count, warmup_clips=WARMUP, seed=seed, threads=torch.get_num_threads(),
                  machine=dict(python=platform.python_version(), torch=torch.__version__,
                               processor=platform.processor(), cpus=os.cpu_count()),
                  minutes=round((perf_counter() - start)/60, 1))
    for mode, values in calls.items():
        record[mode] = dict(total=summary([c["total"] for c in values]),
                            model=summary([c["seconds_model"] for c in values if c["seconds_model"] > 0]))
    out = RESULTS/"v39e_latency_boston.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(json.dumps(record, indent=2))
    print("wrote", out.relative_to(ROOT), flush=True)


# ---------------------------------------------------------------- report and rule

def decide(tables, margins=None, margin=MARGIN):
    """tables: {city: {(cohort, metric): row}} of the pooled attention-to-map rows. The rule of docs/v39e.md."""
    from experiments.v2_p2_dev import MARGINS, qualifies
    margins = MARGINS if margins is None else margins
    checks = {c: qualifies(rows) for c, rows in tables.items()}
    errors = {c: dict(reference=float(rows["all", "mean_error"]["reference_value"]),
                      candidate=float(rows["all", "mean_error"]["candidate_value"])) for c, rows in tables.items()}
    reference = float(np.mean([e["reference"] for e in errors.values()]))
    candidate = float(np.mean([e["candidate"] for e in errors.values()]))
    safe = all(all(v.values()) for v in checks.values())
    better = candidate < reference - margin
    adopted = safe and better
    return dict(rule=f"docs/v39e.md: in both cities overlap and off-map estimates at most +{margins['overlap']} and "
                     f"+{margins['off_map']}, hold reaches_2m upper bound at most +{margins['hold_departure_high']}, "
                     f"and a two-city mean error more than {margin} m below attention's",
                checks=checks, mean_error=errors, two_city_mean=dict(reference=reference, candidate=candidate),
                within_margins=safe, lower_by_margin=better, adopted=adopted,
                decision=f"{MODE} adopted as the V3 development encoder" if adopted else f"{REFERENCE} stays")


def drive_interval(diff, parents, draws=DRAWS, seed=RNG):
    """Mean of per-clip differences, with a 95% interval from resampling whole drives."""
    drives, inverse = np.unique(parents, return_inverse=True)
    sums = np.bincount(inverse, weights=diff, minlength=len(drives))
    counts = np.bincount(inverse, minlength=len(drives))
    pick = np.random.default_rng(seed).integers(0, len(drives), (draws, len(drives)))
    boot = sums[pick].sum(1)/counts[pick].sum(1)
    return float(diff.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def groups(name, chunk=512):
    """Per clip, from its first cached row (tick 0): vehicle count group and whether any vehicle has an
    eligible lane segment (V3.9b relations)."""
    import torch
    from scipy.spatial import cKDTree
    from src.datasets.scene_context import MapIndex
    from src.models.v2_planner import batch
    from v39.geometry import relations
    pool = ROOT/"artifacts/v2"
    with np.load(pool/f"segments_{name}.npz") as z:
        idx = MapIndex(z["points"], z["heading"], z["key"], z["group"], cKDTree(z["points"].reshape(-1, 2)))
    fields = ("ego", "times", "speed", "agents", "agent_mask", "segments", "pose", "lane_flags")
    with np.load(pool/f"samples_{name}.npz") as z:
        tokens = z["T"]
        n = len(tokens)
        require(np.array_equal(z["clip"][:n], np.arange(n)) and (z["tick"][:n] == 0).all(), "Unexpected row order")
        data = {k: z[k][:n] for k in fields}
    counts = data["agent_mask"].sum(1)
    matched = np.zeros(n, bool)
    with torch.no_grad():
        for start in range(0, n, chunk):
            rows = np.arange(start, min(n, start + chunk))
            matched[rows] = relations(batch(data, rows, idx, trim=False)).matched.any(1).numpy()
    vehicles = np.where(counts == 0, "0", np.where(counts == 1, "1", "2+")).astype(str)
    return tokens, dict(vehicles=vehicles, lane_match=np.where(matched, "any", "none").astype(str))


def report():
    from experiments.round6_report import cohorts
    from experiments.round65_calibrate import table
    from experiments.round8_mpc import ROWS
    from experiments.v2_data import load
    from v3.status import KEYS, inspect_run, status
    verified = {(r["city"], r["mode"], r["seed"]) for r in status()}
    require(all((c, REFERENCE, s) in verified for c in CITIES for s in SEEDS), "Missing V3.3 attention replays")
    with ZipFile(archive()) as z:
        key, read = map_models()
        weights = {seed: read(z, seed)[1]["weights"] for seed in SEEDS}
    paired, closed, subgroups, tables = [], [], [], {}
    for name in CITIES:
        d = load(name)
        runs = {}
        for seed in SEEDS:
            with np.load(REFERENCE_RUNS/f"{name}_{REFERENCE}_{seed}.npz") as zz:
                np.testing.assert_array_equal(zz["T"], d["T"])
                runs[REFERENCE, seed] = {k: zz[k].astype(float) for k in KEYS}
                closed.append(dict(city=name, mode=REFERENCE, seed=seed, seconds=float(zz["seconds"]),
                                   **{k: float(runs[REFERENCE, seed][k].mean()) for k in KEYS}))
            path = run_path(name, seed)
            if not path.exists():
                raise SystemExit(f"Missing {path.name}; run replay {name} first")
            check_run(path, d, weights[seed], key)
            with np.load(path) as zz:
                runs[MODE, seed] = {k: zz[k].astype(float) for k in KEYS}
                closed.append(dict(city=name, mode=MODE, seed=seed, seconds=float(zz["seconds"]),
                                   **{k: float(runs[MODE, seed][k].mean()) for k in KEYS}))
        rows = table(d, cohorts(d), runs, ROWS, (REFERENCE, MODE))
        paired += [[name, REFERENCE, MODE, row[0].replace(" ", "_"), *row[1:]] for row in rows]
        tables[name] = {(r[1], r[2]): dict(zip(("cohort", "metric", "clips", "drives", "reference_value",
                                                 "candidate_value", "difference", "low", "high"), r[1:10]))
                        for r in rows if r[0] == "all seeds"}
        tokens, labels = groups(name)
        np.testing.assert_array_equal(tokens, d["T"])
        diff = np.mean([runs[MODE, s]["mean_error"] - runs[REFERENCE, s]["mean_error"] for s in SEEDS], 0)
        base = np.mean([runs[REFERENCE, s]["mean_error"] for s in SEEDS], 0)
        for kind, values in labels.items():
            for value in sorted(set(values)):
                keep = values == value
                est, low, high = drive_interval(diff[keep], d["parent"][keep])
                subgroups.append(dict(city=name, group=kind, value=str(value), clips=int(keep.sum()),
                                      drives=len(set(d["parent"][keep])), reference=float(base[keep].mean()),
                                      candidate=float(base[keep].mean() + est), difference=est, low=low, high=high))
    write(RESULTS/"v39e_paired.csv", ["city", "reference", "candidate", "seeds", "cohort", "metric", "clips",
                                      "drives", "reference_value", "candidate_value", "difference", "low", "high",
                                      "drives_lower", "drives_tied", "drives_higher"], paired)
    write(RESULTS/"v39e_closed.csv", list(closed[0]), [list(r.values()) for r in closed])
    write(RESULTS/"v39e_groups.csv", list(subgroups[0]), [list(r.values()) for r in subgroups])
    decision = dict(decide(tables), inputs=key, results_sha256=DIGEST)
    (RESULTS/"v39e_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf8")
    for row in paired:
        if row[3] == "all_seeds":
            print(*row[:3], *row[4:8], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[8:]), sep=" | ")
    print(json.dumps(decision, indent=2))


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("open", "replay", "time", "report"))
    cli.add_argument("args", nargs="*")
    cli.add_argument("--smoke", action="store_true")
    a = cli.parse_args()
    if a.action == "open":
        open_loop()
    elif a.action == "replay":
        if len(a.args) != 2 or a.args[0] not in CITIES:
            cli.error("replay CITY MAP")
        replay(a.args[0], Path(a.args[1]), a.smoke)
    elif a.action == "time":
        if len(a.args) != 1:
            cli.error("time BOSTON_MAP")
        timing(Path(a.args[0]))
    else:
        report()
