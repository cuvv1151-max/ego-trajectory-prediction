"""Do the exported planners give the PyTorch planner's plans, and how long do they take? (deploy/plan.md)

    python -m deploy.check parity      # results/deploy_parity.csv
    python -m deploy.check latency     # results/deploy_latency.csv
    python -m deploy.check loop MAP    # results/deploy_loop.json

Four implementations of the diffusion part of G, from the arrays of one scene to one chosen plan:
torch, the code that every replay so far used; direct and single, the two graphs of deploy/graph.py run by ONNX
Runtime from Python; and cpp, the single graph run by deploy/cpp.

parity compares all sixteen plans and the choice with torch. latency gives every implementation and thread count a
process of its own, in ROUNDS rounds whose order rotates. loop times whole planning calls of G in closed loop on the
100 Boston development clips of experiments/v2_latency.py.
"""
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from deploy.graph import DIRECT, REPO, SAMPLES, SEEDS, SINGLE, locked_model, model_file
from deploy.native import TYPES, Planner, arrays

RESULTS = REPO/"results"
CITIES = ("boston", "singapore")
IMPLEMENTATIONS = ("torch", "direct", "single", "cpp")
THREADS, ROUNDS, WARMUP = (1, 2, 4), 5, 20
PARITY, LATENCY = (1000, 2027), (250, 2028)  # scenes per city, and the seed that draws them
SLOW = 2/3  # below this speed G does not use the diffusion model


def scenes(city, count, seed):
    """Development scenes that G plans with the diffusion model: arrays, segment table and noise keys."""
    from src.models.v2_planner import segment_table
    with np.load(REPO/f"artifacts/v2/samples_{city}.npz") as z:
        rows = np.flatnonzero(z["speed"] >= SLOW)
        rows = np.sort(np.random.default_rng(seed).choice(rows, count, replace=False))
        samples = {k: z[k][rows] for k in TYPES}
    return samples, segment_table(REPO/f"artifacts/v2/segments_{city}.npz"), rows


def implementation(name, seed, threads):
    """A function from (samples, table, key), with one scene in samples, to its sixteen plans and the chosen one."""
    from src.models.v2_diffusion import choose, sample_rows, start_noise
    from src.models.v2_planner import batch
    if name == "torch":
        import torch
        torch.set_num_threads(threads)
        model, _ = locked_model(seed)

        def plan(samples, table, key):
            plans = sample_rows(model, samples, table, True, [key], SAMPLES)
            return plans[0], choose(plans)[0]
    elif name == "cpp":
        planner = Planner(model_file(seed), threads)

        def plan(samples, table, key):
            plans, best = planner.plan(arrays(samples), 0, table, start_noise([key], SAMPLES)[0])
            return plans, plans[best]
    else:
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        session = onnxruntime.InferenceSession(str(model_file(seed, name == "direct")), options,
                                               providers=["CPUExecutionProvider"])

        def plan(samples, table, key):
            b = {k: v.numpy() for k, v in batch(samples, np.arange(1), table).items()}
            b["noise"] = start_noise([key], SAMPLES)
            if name == "single":
                vehicles, lanes = b["agent_mask"][0], b["lane_mask"][0]
                b = dict(ego=b["ego"][0], times=b["times"][0], speed=b["speed"], agents=b["agents"][0][vehicles],
                         lanes=b["lanes"][0][lanes], lane_flags=b["lane_flags"][0][lanes], noise=b["noise"][0])
            plans = session.run(None, {k: b[k] for k in (SINGLE if name == "single" else DIRECT)})[0]
            plans = plans.reshape(1, SAMPLES, 6, 2)
            return plans[0], choose(plans)[0]
    return plan


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path.relative_to(REPO), flush=True)


def parity(seeds=SEEDS, count=PARITY[0], out=RESULTS/"deploy_parity.csv"):
    rows = []
    for seed in seeds:
        run = {name: implementation(name, seed, 2) for name in IMPLEMENTATIONS}
        for city in CITIES:
            samples, table, picked = scenes(city, count, PARITY[1])
            gaps = {name: [] for name in IMPLEMENTATIONS[1:]}
            for i, row in enumerate(picked):
                one = {k: v[i:i + 1] for k, v in samples.items()}
                plans, chosen = run["torch"](one, table, (seed, int(row), 0))
                for name, found in gaps.items():
                    other, choice = run[name](one, table, (seed, int(row), 0))
                    found.append((np.abs(other - plans).max(), np.abs(choice - chosen).max()))
            for name, found in gaps.items():
                every, choice = np.array(found).T
                rows.append(dict(seed=seed, city=city, implementation=name, scenes=len(picked),
                                 median_gap_m=f"{np.median(every):.3g}", max_gap_m=f"{every.max():.3g}",
                                 other_choice=int((choice > .001).sum()), max_choice_gap_m=f"{choice.max():.3g}"))
                print(rows[-1], flush=True)
    write(out, rows)


def timed(name, threads, seed, count):
    """Milliseconds per planning call over the latency scenes, after WARMUP calls."""
    plan = implementation(name, seed, threads)
    work = []
    for city in CITIES:
        samples, table, picked = scenes(city, count, LATENCY[1])
        work += [({k: v[i:i + 1] for k, v in samples.items()}, table, (seed, int(row), 0))
                 for i, row in enumerate(picked)]
    for call in work[:WARMUP]:
        plan(*call)
    spent = []
    for call in work:
        start = time.perf_counter()
        plan(*call)
        spent.append(1000*(time.perf_counter() - start))
    return np.array(spent)


def latency(seed=SEEDS[0], count=LATENCY[0], rounds=ROUNDS, threads=THREADS, out=RESULTS/"deploy_latency.csv"):
    rows, arms = [], [(name, t) for t in threads for name in IMPLEMENTATIONS]
    with tempfile.TemporaryDirectory() as folder:
        for r in range(rounds):
            for name, t in arms[r % len(arms):] + arms[:r % len(arms)]:
                file = Path(folder)/"spent.npy"
                arguments = [name, t, seed, count, file]
                subprocess.run([sys.executable, "-m", "deploy.check", "time", *map(str, arguments)], check=True,
                               cwd=REPO)
                spent = np.load(file)
                rows.append(dict(implementation=name, threads=t, round=r + 1, calls=len(spent),
                                 **{f"p{q}_ms": f"{np.percentile(spent, q):.3f}" for q in (50, 95, 99)}))
                print(rows[-1], flush=True)
    write(out, rows)


def loop(map_path, out=RESULTS/"deploy_loop.json", count=100):
    """Whole planning calls of G, one clip at a time, as experiments/v2_p5.py times them."""
    import torch
    from deploy.native import install
    from experiments import v2_latency as harness
    from experiments.round8_mpc import CONFIG
    from experiments.v2_data import check_map, load, read_routes, signals
    from experiments.v2_dev_replay import index_for
    from experiments.v2_p2_dev import r0_planner
    from src.datasets.scene_context import Lights
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import V1Policy
    from src.simulation.v2_lazy import LazyHybrid
    install()
    torch.set_num_threads(harness.THREADS)
    name, seed = "boston", harness.SEED
    check_map(map_path, name)
    d = load(name)
    layers, index = index_for(map_path, name)
    area, lights = mpc.Drivable(list(layers[1].values()) + layers[2]), Lights.load(signals(name), d)
    routes, r0 = read_routes(name, d), r0_planner(seed, map_path, d)
    clips = np.sort(np.random.default_rng(0).choice(len(d["T"]), harness.WARMUP + count, replace=False))

    def system(model):
        def make(i, single):
            r0.variant, r0.active, r0.world, r0.weights = "switch", [], [], []
            return LazyHybrid(V1Policy(r0), model, index, harness.Shifted(lights, i), [routes[i]], seed=seed)
        return make
    systems = dict(torch=system(locked_model(seed)[0]), cpp=system(Planner(model_file(seed), harness.THREADS)))
    calls = harness.measure(d, clips, systems, lambda single: mpc_hold.make(
        "H2", area, mpc_hold.Traffic(single["boxes"], single["offsets"], single["times"]), CONFIG))
    record = dict(set=name, clips=count, seed=seed, threads=harness.THREADS, machine=machine())
    for system_name, spent in calls.items():
        model = [c for c in spent if c["seconds_model"] > 0]
        record[system_name] = dict(all_calls=harness.summary([c["total"] for c in spent]),
                                   model_calls=harness.summary([c["total"] for c in model]),
                                   tokens=harness.summary([c["seconds_tokens"] for c in model]),
                                   model=harness.summary([c["seconds_model"] for c in model]))
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


def machine():
    import onnxruntime
    import torch
    return dict(system=platform.platform(), processor=platform.processor() or platform.machine(), cpus=os.cpu_count(),
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                onnxruntime=onnxruntime.__version__)


if __name__ == "__main__":
    command, rest = (sys.argv[1:] or [""])[0], sys.argv[2:]
    if command == "parity":
        parity()
    elif command == "latency":
        latency()
    elif command == "loop" and rest:
        loop(Path(rest[0]))
    elif command == "time":  # one process of latency
        np.save(rest[4], timed(rest[0], int(rest[1]), int(rest[2]), int(rest[3])))
    else:
        raise SystemExit(__doc__)
