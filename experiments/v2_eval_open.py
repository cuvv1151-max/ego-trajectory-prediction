"""P1: open-loop errors on a development set (docs/v2_dev.md).

    python -m experiments.v2_eval_open MAP SET

SET is boston or singapore. Compares, on the same samples (experiments/v2_cache.py):
- every trained P1 model in artifacts/v2 (p1_{variant}_{seed}.pt);
- constant velocity along the current heading;
- R0's planner (the calibrated fixed switch) for each seed, given the same logged contexts.

Held samples are those whose logged ego moves less than 0.5 m in 3 s; a held sample departs when
a plan ends 2 m or more away. Starts are samples at under 0.1 m/s whose logged ego moves 2 m or
more. For the two route variants, departures on held samples are split by how much of the route
came from the log, to check the residual noted under Navigation.
Writes results/v2_p1_open_{SET}.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.round65_calibrate import policy
from experiments.round7_mpc import check_map
from experiments.v2_data import DEVELOPMENT, FOLDER, REPO, city, load, routes_path
from experiments.v2_train import SEEDS, predict
from src.datasets.v2_samples import TICKS, logged_context
from src.models.v2_planner import RegressionPlanner, segment_table
from src.simulation.runner_v2 import V1Policy

FIELDS = ("ego", "times", "speed", "agents", "agent_mask", "segments", "lane_flags", "pose", "target", "clip", "tick")


def scores(plan, samples, held, start, covered):
    dist = np.linalg.norm(plan - samples["target"], axis=-1)
    final = np.linalg.norm(plan[:, -1], axis=1)
    out = dict(ade=float(dist.mean()), fde=float(dist[:, -1].mean()),
               ade_tick0=float(dist[samples["tick"] == 0].mean()),
               held_departure=float((final[held] >= 2).mean()), start_reach=float((final[start] >= 2).mean()))
    short = covered[samples["clip"]] < 60
    out["held_departure_route_logged_under_60m"] = float((final[held & short] >= 2).mean()) if (held & short).any() else None
    out["held_departure_route_logged_60m_plus"] = float((final[held & ~short] >= 2).mean())
    return out


def r0_plans(map_path, name, seed, samples):
    d = load(name)
    np.testing.assert_array_equal(d["T"], samples["T"])
    p = policy(seed, map_path, "calibrated")
    assert set(p.gate["drives"]).isdisjoint(d["parent"])
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    adapter = V1Policy(p)
    plans = {tick: adapter.plan(logged_context(d, tick)) for tick in TICKS}
    out = np.zeros(samples["target"].shape, np.float32)
    for tick, plan in plans.items():
        rows = samples["tick"] == tick
        out[rows] = plan[samples["clip"][rows]]
    return out


def main(map_path, name):
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    map_path = Path(map_path)
    check_map(map_path, city(name))
    torch.set_num_threads(2)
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
    speed = samples["speed"][:, None]*.5*np.arange(1, 7)
    record["systems"]["constant velocity"] = scores(np.stack([speed, np.zeros_like(speed)], -1), samples, held, start, covered)
    for path in sorted(FOLDER.glob("p1_*_*.pt")):
        saved = torch.load(path, weights_only=False)
        c = saved["config"]
        model = RegressionPlanner(c["width"], c["layers"], c["heads"], c["dropout"])
        model.load_state_dict(saved["state"])
        plan = predict(model, samples, table, saved["variant"] == "route")
        record["systems"][f"P1 {saved['variant']} {saved['seed']}"] = scores(plan, samples, held, start, covered)
        print(path.name, record["systems"][f"P1 {saved['variant']} {saved['seed']}"], flush=True)
    for seed in SEEDS:
        record["systems"][f"R0 planner {seed}"] = scores(r0_plans(map_path, name, seed, samples), samples, held, start, covered)
        print("R0 planner", seed, record["systems"][f"R0 planner {seed}"], flush=True)
    out = REPO/"results"/f"v2_p1_open_{name}.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(REPO))


if __name__ == "__main__":
    main(*sys.argv[1:])
