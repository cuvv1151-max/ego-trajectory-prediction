"""Six seconds of nonreactive replay with a pluggable executor (round 7).

Identical to src.simulation.replay.run except that the per-tick command comes from an
executor(state, plan, tick). With Pursuit() it reproduces run() exactly.
"""
import numpy as np

from src.features.observations import observations
from src.models.bicycle import DT, pursuit, step, world_plan


class Pursuit:
    def __call__(self, state, plan, tick):
        return pursuit(state, plan, (tick % 5)*DT)


def run_with(policy, executor, warm, ts, boxes, offsets, mode="greedy", on_plan=None):
    n = len(warm)
    history = warm.copy()
    times = ts.copy()
    frames = list(range(5))
    v = np.linalg.norm(history[:, -1, :2]-history[:, -2, :2], axis=1)/(-ts[:, -2])
    state = np.column_stack([warm[:, -1], v, np.zeros((n, 2))])
    trace = [state]
    for tick in range(60):
        if tick % 5 == 0:
            if tick:
                history = np.concatenate([history[:, 1:], state[:, None, :3]], 1)
                times = np.column_stack([times[:, 1:], np.full(n, tick*DT)])
                frames = frames[1:]+[4+tick]
            raw, actors = observations(history, times, boxes, offsets, frames)
            local = policy.plan(mode, state[:, :3], raw, actors)
            if on_plan is not None:
                local = on_plan(state, raw, local, tick)
            plan = world_plan(state[:, :3], local)
        state = step(state, executor(state, plan, tick))
        trace.append(state)
    result = np.stack(trace, axis=1)
    assert np.isfinite(result).all()
    return result
