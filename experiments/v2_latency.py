"""P5: planning time per tick of R1's planner and of G (docs/v2_dev.md, "P5 plan").

    python -m experiments.v2_latency MAP SET [CLIPS]

Replays CLIPS clips (default 100, a fixed random choice) of a development SET one at a time,
closed loop with H2, on two CPU threads: once with R0's planner, as R1 plans, and once with G
(D_route HS, seed 17). Every planning call is timed; the executor is not. For G the time is also
split into R0's planner, building the tokens and the diffusion model. The first three clips of
each system warm up and are not counted.

Writes results/v2_latency_SET.json with the mean, median, 90th and 99th percentile and maximum
of each series in milliseconds, and the ratio of G's median to R1's.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
THREADS = 2
WARMUP = 3
SEED = 17


def one(d, i):
    """Clip i of d as a set of its own, with its 65 frames of boxes."""
    from src.simulation.runner_v2 import FRAMES
    start, end = d["offsets"][i*FRAMES], d["offsets"][(i + 1)*FRAMES]
    out = dict(poses=d["poses"][i:i + 1], times=d["times"][i:i + 1], boxes=d["boxes"][start:end],
               offsets=d["offsets"][i*FRAMES:(i + 1)*FRAMES + 1] - start)
    out.update({k: d[k][i:i + 1] for k in ("T", "parent") if k in d})
    return out


class Shifted:
    """Traffic lights of clip i, read as clip 0 of a one-clip set."""

    def __init__(self, lights, i):
        self.lights, self.i = lights, i

    def at(self, clip, frame, connector):
        return self.lights.at(self.i + clip, frame, connector)


class Timed:
    """Times every plan call of a run_v2 planner, and the parts G reports."""

    def __init__(self, planner):
        self.planner, self.calls = planner, []

    def plan(self, context):
        before = {k: getattr(self.planner, k, 0.) for k in ("seconds_v1", "seconds_tokens", "seconds_model")}
        start = time.perf_counter()
        out = self.planner.plan(context)
        total = time.perf_counter() - start
        self.calls.append(dict(total=total, **{k: getattr(self.planner, k, 0.) - v for k, v in before.items()}))
        return out


def summary(values):
    import numpy as np
    ms = np.asarray(values)*1000
    return dict(calls=int(len(ms)), mean=round(float(ms.mean()), 2), median=round(float(np.median(ms)), 2),
                p90=round(float(np.percentile(ms, 90)), 2), p99=round(float(np.percentile(ms, 99)), 2),
                max=round(float(ms.max()), 2))


def measure(d, clips, systems, executor, warmup=WARMUP):
    """Per system, the timed calls of every clip after the first warmup clips.

    systems maps a name to a function of (clip index, one-clip set) returning a planner;
    executor is a function of the one-clip set returning a run_v2 executor."""
    from src.simulation.runner_v2 import run_v2
    out = {}
    for name, make in systems.items():
        calls = []
        for j, i in enumerate(clips):
            single = one(d, i)
            timed = Timed(make(i, single))
            run_v2(timed, executor(single), single["poses"][:, :5], single["times"][:, :5], single["boxes"],
                   single["offsets"])
            if j >= warmup:
                calls += timed.calls
        out[name] = calls
    return out


def main(map_path, name, count=100):
    import numpy as np
    import torch
    torch.set_num_threads(THREADS)
    from experiments.round8_mpc import CONFIG
    from experiments.v2_data import DEVELOPMENT, check_map, city, load, read_routes, signals
    from experiments.v2_dev_replay import index_for
    from experiments.v2_p2_dev import model_path, r0_planner
    from src.datasets.scene_context import Lights
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import V1Policy
    from src.simulation.v2_policy import HybridPlanner, V2Planner, load_model
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    check_map(map_path, city(name))
    d = load(name)
    layers, index = index_for(map_path, name)
    area = mpc.Drivable(list(layers[1].values()) + layers[2])
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    clips = np.sort(np.random.default_rng(0).choice(len(d["T"]), WARMUP + int(count), replace=False))
    model, saved = load_model(model_path("D_route", SEED))
    assert (saved["seed"], saved["variant"]) == (SEED, "route")
    r0 = r0_planner(SEED, map_path, d)

    def fresh_r0():
        r0.variant, r0.active, r0.world, r0.weights = "switch", [], [], []
        return V1Policy(r0)
    systems = {
        "R1": lambda i, single: fresh_r0(),
        "G": lambda i, single: HybridPlanner(
            fresh_r0(), V2Planner(model, index, Shifted(lights, i), [routes[i]], samples=16, seed=SEED), "switch"),
    }
    executor = lambda single: mpc_hold.make("H2", area, mpc_hold.Traffic(single["boxes"], single["offsets"],
                                                                          single["times"]), CONFIG)
    start = time.time()
    calls = measure(d, clips, systems, executor)
    record = dict(set=name, clips=int(count), warmup_clips=WARMUP, seed=SEED, threads=torch.get_num_threads(),
                  machine=dict(python=platform.python_version(), torch=torch.__version__,
                               processor=platform.processor(), cpus=os.cpu_count()),
                  R1=summary([c["total"] for c in calls["R1"]]),
                  G=summary([c["total"] for c in calls["G"]]),
                  G_parts={part: summary([c[f"seconds_{part}"] for c in calls["G"]])
                           for part in ("v1", "tokens", "model")},
                  minutes=round((time.time() - start)/60, 1))
    record["G_over_R1_median"] = round(record["G"]["median"]/record["R1"]["median"], 2)
    path = REPO/"results"/f"v2_latency_{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *(int(a) for a in sys.argv[3:]))
