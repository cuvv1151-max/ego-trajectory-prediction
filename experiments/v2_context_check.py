"""P0 on real data: lane and traffic light tokens, and slot sizes (docs/v2_dev.md).

    python -m experiments.v2_context_check MAP CITY

Replays the calibrated fixed switch (R0's planner, seed 17, pursuit tracker) on the development
clips of CITY through run_v2. At every planning tick it counts the vehicles and lane segments
within 60 m, checks that the traffic light cache joins the clips, and times the token builders
at their working sizes. Writes results/v2_context_check_{city}.json. Reads only development drives.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.round65_calibrate import data, policy
from experiments.round65_signal import signals
from experiments.round7_mpc import check_map
from src.datasets.scene_context import Lights, MapIndex, map_tokens, scene_tokens
from src.features.hdmap import read_map
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import FRAMES, V1Policy, run_v2

RESULTS = Path(__file__).resolve().parents[1]/"results"
RADIUS = 60.


def vehicles_near(context):
    counts = np.diff(context.offsets).reshape(-1, FRAMES)
    out = np.zeros(len(context.state), int)
    for i, pose in enumerate(context.history[:, -1]):
        start = context.offsets[i*FRAMES + context.current]
        rows = context.boxes[start:start + counts[i, context.current]]
        out[i] = int((np.linalg.norm(rows[:, 1:3] - pose[:2], axis=1) <= RADIUS).sum())
    return out


def segments_near(context, index):
    count = index.points.shape[1]
    near = index.tree.query_ball_point(context.history[:, -1, :2], RADIUS)
    return np.array([len(np.unique(np.asarray(p, int) // count)) for p in near])


def summary(values, slots):
    values = np.asarray(values)
    return dict(p50=float(np.percentile(values, 50)), p90=float(np.percentile(values, 90)),
                p99=float(np.percentile(values, 99)), max=int(values.max()),
                **{f"share_above_{s}": float((values > s).mean()) for s in slots})


def main(map_path, city):
    map_path = Path(map_path)
    check_map(map_path, city)
    d = data(city)
    layers = read_map(map_path)
    index = MapIndex.build(layers[0])
    lights = Lights.load(signals(city), d)
    p = policy(17, map_path, "calibrated")
    assert set(p.gate["drives"]).isdisjoint(d["parent"])
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    stats = dict(vehicles=[], segments=[], lit=[], seconds_vehicles=0., seconds_lanes=0.)

    def inspect(state, context, local, tick):
        stats["vehicles"].append(vehicles_near(context))
        stats["segments"].append(segments_near(context, index))
        start = time.time()
        scene_tokens(context, k=48, radius=RADIUS)
        middle = time.time()
        tokens = map_tokens(context, index, lights, m=96, radius=RADIUS)
        stats["seconds_vehicles"] += middle - start
        stats["seconds_lanes"] += time.time() - middle
        stats["lit"].append(tokens.attributes[:, :, 1:].any((1, 2)))
        return local

    run_v2(V1Policy(p), Pursuit(), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"],
           on_plan=inspect)
    contexts = len(d["poses"]) * len(stats["vehicles"])
    record = dict(
        city=city, clips=int(len(d["poses"])), planning_ticks=len(stats["vehicles"]),
        segments_in_map=int(len(index.key)), signal_reports=len(lights.states),
        vehicles_within_60m=summary(np.concatenate(stats["vehicles"]), (32, 48, 64)),
        segments_within_60m=summary(np.concatenate(stats["segments"]), (64, 96, 128, 160)),
        share_with_red_or_green_connector=float(np.concatenate(stats["lit"]).mean()),
        ms_per_clip_vehicle_tokens=round(1000*stats["seconds_vehicles"]/contexts, 3),
        ms_per_clip_lane_tokens=round(1000*stats["seconds_lanes"]/contexts, 3))
    out = RESULTS/f"v2_context_check_{city}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print("wrote", out.relative_to(RESULTS.parent))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main(*sys.argv[1:])
