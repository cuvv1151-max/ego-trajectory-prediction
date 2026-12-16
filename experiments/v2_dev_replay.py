"""P1 gate: closed-loop development replays of the imitation planner (docs/v2_dev.md).

    python -m experiments.v2_dev_replay dev MAP SET [JOBS]
    python -m experiments.v2_dev_replay report SET

SET is boston or singapore. `dev` replays every P1 model (route and free variants, seeds 17,
37 and 73) with the pursuit tracker and with the hold-rule MPC H2, on every development clip,
skipping replays already saved and never overwriting. JOBS replays run side by side in separate
processes (default 1); most of the time goes to the MPC and token building on the CPU, so CPU
cores, not a GPU, are what speed this up. Each process holds its own copy of the set. `report` compares, seed for seed and with
the paired drive bootstrap of rounds 6.5 to 8:
- P1 with pursuit against R0 (the calibrated fixed switch with pursuit, round 7 replays);
- P1 with H2 against R1 (the same switch with H2, round 8 replays);
- the route variant against the route-free variant, for each executor.
Writes artifacts/v2/replays/*.npz and results/v2_p1_closed_{SET}.csv.
"""
import csv
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from experiments.round6_report import cohorts
from experiments.round65_calibrate import table
from experiments.round7_mpc import METRICS, check_map, output as round7
from experiments.round8_mpc import CONFIG, ROWS, output as round8
from experiments.v2_data import DEVELOPMENT, FOLDER, REPO, city, load, read_routes, signals
from experiments.v2_train import SEEDS, VARIANTS
from src.datasets.route import read_groups
from src.datasets.scene_context import Lights, MapIndex
from src.evaluation.replay import stats
from src.features.hdmap import read_map
from src.models import mpc, mpc_hold
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import run_v2
from src.simulation.v2_policy import V2Planner, load_model

EXECUTORS = ("pursuit", "H2")
REPLAYS = FOLDER/"replays"


def output(name, variant, seed, executor):
    return REPLAYS/f"p1_{variant}_{seed}_{executor}_{name}.npz"


def index_for(map_path, name):
    """The map's lane segments, checked against the table the samples were built with."""
    layers = read_map(map_path)
    index = MapIndex.build(layers[0], read_groups(map_path))
    arrays = (index.points, index.heading, index.key, index.group)
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()
    with np.load(FOLDER/f"segments_{city(name)}.npz") as z:
        if str(z["sha256"]) != digest:
            raise SystemExit("The map's lane segments differ from those the samples were built with")
    return layers, index


def evaluate(map_path, name, jobs=1):
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    map_path = Path(map_path)
    check_map(map_path, city(name))
    todo = [(v, s, e) for v in VARIANTS for s in SEEDS for e in EXECUTORS if not output(name, v, s, e).exists()]
    if not todo:
        print(name, "already complete", flush=True)
        return
    REPLAYS.mkdir(parents=True, exist_ok=True)
    missing = [f"p1_{v}_{s}.pt" for v in VARIANTS for s in SEEDS if not (FOLDER/f"p1_{v}_{s}.pt").exists()]
    if missing:
        raise SystemExit(f"Missing models: {', '.join(missing)}")
    if jobs <= 1:
        replay(map_path, name, todo)
        return
    threads = max(1, (os.cpu_count() or 1)//jobs)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(replay, map_path, name, [job], threads) for job in todo]):
            future.result()


def replay(map_path, name, todo, threads=None):
    """Replay the given (variant, seed, executor) jobs of one set, saving each when done."""
    if threads:
        torch.set_num_threads(threads)
    d = load(name)
    layers, index = index_for(map_path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    for variant, seed, executor in todo:
        path = FOLDER/f"p1_{variant}_{seed}.pt"
        model, saved = load_model(path)
        assert (saved["variant"], saved["seed"]) == (variant, seed)
        planner = V2Planner(model, index, lights, routes if variant == "route" else None)
        ex = Pursuit() if executor == "pursuit" else mpc_hold.make(
            "H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_v2(planner, ex, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time() - start
        values = stats(trace, d, rings)
        model_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        np.savez(output(name, variant, seed, executor), variant=variant, seed=seed, executor=executor, set=name,
                 model_sha256=model_sha, T=d["T"], parent=d["parent"], seconds=seconds,
                 seconds_tokens=planner.seconds_tokens, seconds_model=planner.seconds_model,
                 **{k: values[k] for k in METRICS})
        print(f"{name} P1 {variant} {seed} {executor}: mean error {values['mean_error'].mean():.4f}, "
              f"overlap {values['overlap'].mean():.4f}, off map {values['off_map'].mean():.4f} ({seconds:.0f} s)",
              flush=True)


def runs(name, d):
    out = {}
    for seed in SEEDS:
        for key, path in (("R0", round7(name, "R0", seed)), ("R1", round8(name, "H2", seed))):
            with np.load(path) as z:
                np.testing.assert_array_equal(z["T"], d["T"])
                out[key, seed] = {k: z[k].astype(float) for k in METRICS}
        for variant in VARIANTS:
            for executor in EXECUTORS:
                path = output(name, variant, seed, executor)
                if not path.exists():
                    raise SystemExit(f"Missing {path.name}; run dev first")
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["T"], d["T"])
                    out[f"P1 {variant} {executor}", seed] = {k: z[k].astype(float) for k in METRICS}
    return out


PAIRS = tuple([("R0", "P1 route pursuit"), ("R0", "P1 free pursuit"), ("R1", "P1 route H2"), ("R1", "P1 free H2"),
               ("P1 free pursuit", "P1 route pursuit"), ("P1 free H2", "P1 route H2")])


def report(name):
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    d = load(name)
    g = cohorts(d)
    r = runs(name, d)
    rows = []
    for reference, candidate in PAIRS:
        rows += [[reference, candidate, *row] for row in table(d, g, r, ROWS, (reference, candidate))]
    path = REPO/"results"/f"v2_p1_closed_{name}.csv"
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


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    command = sys.argv[1]
    if command == "dev":
        evaluate(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    elif command == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
