"""Exploratory pilot for round 8 candidates, on development data only.

    python -m experiments.round8_pilot run MAP CITY SEED
    python -m experiments.round8_pilot report

Systems: R0 (calibrated switch, pursuit tracker), M (registered MPC configuration mpc2),
MA (contact cost only for vehicles ahead), MH (no positive acceleration offset while the plan
stops), MAH (both), and S (distilled student). Boston uses all 30 development drives;
Singapore uses 30 of its 100 development drives. No round 7 or later test drive is read.
Results guide the choice of the next plan; they are not confirmatory.
"""
import hashlib
import sys
import time

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS
from experiments.multicity_split import load
from experiments.round6_report import cohorts, contrast
from experiments.round65_calibrate import policy
from experiments.round65_prepare import folder
from experiments.round7_mpc import METRICS, check_map
from experiments.round7_confirm import contact_side
from experiments.singapore_eval import First
from experiments.train_distill import load_student
from src.datasets.replay import subset
from src.evaluation.replay import stats
from src.features.hdmap import read_map
from src.models import mpc
from src.models.bicycle import CENTER
from src.simulation.executor import Pursuit, run_with
from src.simulation.replay import run

SYSTEMS = ("R0", "M", "MA", "MH", "MAH", "S")
CONFIG = mpc.GRID[2]
STOP = 1.
SINGAPORE_DRIVES = 30


class Pilot(mpc.MPC):
    def __init__(self, *args, ahead=False, hold=False, **kw):
        super().__init__(*args, **kw)
        self.ahead, self.hold = ahead, hold

    def contacts(self, state, roll, tick, rows):
        ep, box, vel = rows
        if self.ahead and len(ep):
            c, s = np.cos(state[ep, 2]), np.sin(state[ep, 2])
            u = (box[:, 0]-state[ep, 0]-CENTER*c)*c + (box[:, 1]-state[ep, 1]-CENTER*s)*s
            ep, box, vel = ep[u > 0], box[u > 0], vel[u > 0]
        return super().contacts(state, roll, tick, (ep, box, vel))

    def costs(self, state, plan, tick, roll):
        cost = super().costs(state, plan, tick, roll)
        if self.hold:
            stop = np.linalg.norm(plan[:, -1]-state[:, :2], axis=1) < STOP
            cost[np.ix_(stop, self.offsets[:, 0] > 0)] = np.inf
        return cost


def data(city):
    if city == "boston":
        return load("dev")
    with np.load(folder("development")/"replay.npz") as z:
        d = dict(z)
    drives = sorted(set(d["parent"]), key=lambda p: hashlib.sha256(("round8-pilot:"+p).encode()).digest())
    take = np.isin(d["parent"], drives[:SINGAPORE_DRIVES])
    out = subset(d, take)
    out.update(T=d["T"][take], parent=d["parent"][take], times=d["times"][take])
    return out


def output(city, system, seed):
    return DIR/f"p8_{city}_{system}_{seed}.npz"


def replay(system, seed, map_path, d, layers, area):
    args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
    if system == "S":
        return run(First(load_student(layers, d["parent"], seed, "student")), "greedy", *args)
    p = policy(seed, map_path, "calibrated")
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    if system == "R0":
        return run_with(p, Pursuit(), *args)
    traffic = mpc.Traffic(d["boxes"], d["offsets"], d["times"])
    ex = Pilot(area, traffic, CONFIG["contact"], CONFIG["map"], CONFIG["margin"],
               ahead="A" in system, hold="H" in system)
    return run_with(p, ex, *args)


def evaluate(map_path, city, seed):
    check_map(map_path, city)
    d = data(city)
    layers = read_map(map_path)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    for system in SYSTEMS:
        if output(city, system, seed).exists():
            continue
        start = time.time()
        trace = replay(system, seed, map_path, d, layers, area)
        values = stats(trace, d, rings)
        np.savez(output(city, system, seed), T=d["T"], parent=d["parent"], side=contact_side(trace, d),
                 seconds=time.time()-start, **{k: values[k] for k in METRICS})
        print(city, seed, system, f"{values['mean_error'].mean():.4f}", f"({time.time()-start:.0f} s)", flush=True)


ROWS = (("all", "mean_error", 1, "m"), ("all", "overlap", 100, "pp"), ("all", "off_map", 100, "pp"),
        ("hold", "reaches_2m", 100, "pp"), ("near", "reaches_2m", 100, "pp"), ("all", "progress", 1, "m"),
        ("all", "jerk_rms", 1, ""))


def report():
    for city in ("boston", "singapore"):
        d = data(city)
        g = cohorts(d)
        runs = {(s, seed): dict(np.load(output(city, s, seed))) for s in SYSTEMS for seed in SEEDS}
        mean = {(s, k): np.mean([runs[s, seed][k] for seed in SEEDS], 0) for s in SYSTEMS for k in METRICS}
        print(f"\n{city}: {len(d['T'])} clips, {len(set(d['parent']))} drives; rates for R0, others as differences")
        for cohort, metric, scale, unit in ROWS:
            m = g[cohort]
            line = [f"{cohort:4s} {metric:10s} R0 {scale*mean['R0', metric][m].mean():8.3f}"]
            for s in SYSTEMS[1:]:
                diff, lo, hi, *_ = contrast((mean[s, metric]-mean["R0", metric])[m], d["parent"][m])
                line.append(f"{s} {scale*diff:+.2f} [{scale*lo:+.2f},{scale*hi:+.2f}]")
            print(" | ".join(line))
        for s in SYSTEMS:
            side = np.stack([runs[s, seed]["side"] for seed in SEEDS])
            print(f"  {s:3s} first contact ahead {100*(side == 1).mean():.2f}%  other {100*(side == 2).mean():.2f}%  "
                  f"run {np.mean([float(runs[s, seed]['seconds']) for seed in SEEDS]):.0f} s")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "run":
        from pathlib import Path
        evaluate(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        report()
