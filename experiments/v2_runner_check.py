"""P0 gate on real data: the v2 runner must reproduce v1 replays exactly (docs/v2_plan.md).

    python -m experiments.v2_runner_check MAP CITY [SEED]

CITY is boston or singapore; MAP is that city's map.gpkg. On the development clips of CITY,
the calibrated fixed switch (R0's planner) is replayed twice with each executor, the pursuit
tracker and the hold-rule MPC H2: once with v1's run_with and once with run_v2 through
V1Policy. Every trace must be identical. It also counts the vehicles within 60 m at each
clip's first planning tick, to size the agent slots of the scene encoder.

Writes results/v2_runner_check_{city}_{seed}.json. Reads only development drives.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.round65_calibrate import data, policy
from experiments.round7_mpc import check_map
from experiments.round8_mpc import CONFIG
from src.datasets.scene_context import scene_tokens
from src.features.hdmap import read_map
from src.models import mpc, mpc_hold
from src.simulation.executor import Pursuit, run_with
from src.simulation.runner_v2 import V1Policy, run_v2

RESULTS = Path(__file__).resolve().parents[1]/"results"


def planner(seed, map_path, d):
    p = policy(seed, map_path, "calibrated")
    assert set(p.gate["drives"]).isdisjoint(d["parent"])
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    return p


def main(map_path, city, seed=17):
    map_path, seed = Path(map_path), int(seed)
    check_map(map_path, city)
    d = data(city)
    layers = read_map(map_path)
    area = mpc.Drivable(list(layers[1].values()) + layers[2])
    args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
    executors = {
        "pursuit": Pursuit,
        "H2": lambda: mpc_hold.make("H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG),
    }
    record = dict(city=city, seed=seed, clips=int(len(d["poses"])), drives=int(len(set(d["parent"]))), runs={})
    counts = []

    def count(state, context, local, tick):
        if tick == 0:
            tokens = scene_tokens(context, k=256, radius=60.)
            counts.extend(tokens.mask.sum(1).tolist())
        return local

    for name, make in executors.items():
        start = time.time()
        old = run_with(planner(seed, map_path, d), make(), *args)
        middle = time.time()
        new = run_v2(V1Policy(planner(seed, map_path, d)), make(), *args,
                     on_plan=count if name == "pursuit" else None)
        end = time.time()
        identical = bool(np.array_equal(old, new))
        record["runs"][name] = dict(identical=identical, seconds_v1=round(middle-start, 1),
                                    seconds_v2=round(end-middle, 1),
                                    max_abs_difference=float(np.abs(old-new).max()))
        print(f"{city} {seed} {name}: {'identical' if identical else 'DIFFERENT'} "
              f"(v1 {middle-start:.0f} s, v2 {end-middle:.0f} s)", flush=True)
    counts = np.array(counts)
    record["vehicles_within_60m"] = dict(
        p50=float(np.percentile(counts, 50)), p90=float(np.percentile(counts, 90)),
        p99=float(np.percentile(counts, 99)), max=int(counts.max()),
        share_above_32=float((counts > 32).mean()))
    print("vehicles within 60 m at the first tick:", record["vehicles_within_60m"], flush=True)
    out = RESULTS/f"v2_runner_check_{city}_{seed}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(RESULTS.parent))
    if not all(r["identical"] for r in record["runs"].values()):
        raise SystemExit("run_v2 does not reproduce run_with")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main(*sys.argv[1:])
