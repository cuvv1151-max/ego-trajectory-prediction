"""Closed-loop replay of round 9's systems among recorded or reacting vehicles (v7/plan.md)."""
import time

import numpy as np

from experiments.round7_confirm import contact_side
from experiments.round7_mpc import METRICS
from round9.score import PLANS
from src.evaluation.replay import stats
from src.simulation.runner_v2 import run_v2
from v7.traffic import Driver, Reacting, Traffic

# "recorded" is the replay of rounds 6 to 9. "reacting" holds nuPlan's IDM values and is the setting that is judged.
# The other two ask whether the conclusions depend on how well the other drivers drive.
MODES = {"recorded": None, "reacting": Driver(), "careless": Driver(headway=1., hardest=4.),
         "slow": Driver(reaction=10)}


def replay(system, d, lights, routes, mode):
    """The trace of every clip and its metrics, measured against the vehicles as they moved in this replay."""
    planner, executor = system.planner(d, lights, routes), system.executor(d)
    traffic = Traffic(d, MODES[mode])
    both = Reacting(planner, executor, traffic)
    start = time.perf_counter()
    trace = run_v2(both, both, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
    seconds = time.perf_counter()-start
    boxes, offsets = traffic.rows()
    live = dict(d, boxes=boxes, offsets=offsets)
    values = stats(trace, live, system.city.rings)
    out = dict(trace=trace, side=contact_side(trace, live), seconds=seconds, plans=PLANS*len(trace),
               **{k: values[k] for k in METRICS}, **reactions(traffic, len(trace)))
    if system.name == "P":
        out.update(planner.fallbacks)
    else:
        out["r0_plans"] = (planner.v1 if system.name == "G" else planner).clips
    return out


def reactions(traffic, n):
    """Per clip: vehicles that left their recording, the farthest any was behind it, and the strongest braking."""
    if traffic.driver is None:
        return dict(reacted=np.zeros(n, int), lag=np.zeros(n), braking=np.zeros(n))
    clip, lag, braking = traffic.tracks.clip, np.zeros(n), np.zeros(n)
    np.maximum.at(lag, clip, traffic.lag)
    np.maximum.at(braking, clip, traffic.braking)
    return dict(reacted=np.bincount(clip[traffic.reacted], minlength=n), lag=lag, braking=braking)
