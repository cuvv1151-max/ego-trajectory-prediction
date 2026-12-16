"""Six seconds of nonreactive replay where the planner sees a context, not fixed features (v2).

The loop is the one in src.simulation.executor.run_with: 60 ticks of 0.1 s, a new plan every
five ticks, and a pluggable executor. The difference is what the planner receives. Instead of
the 21 ego features and five nearby actors, it gets a Context with the ego state and history
and every vehicle row observed so far. Rows from later frames are removed before the planner
sees them, so a planner cannot use the future even by accident.

V1Policy wraps a v1 policy. Wrapped, it reproduces run_with exactly.
"""
from dataclasses import dataclass

import numpy as np

from src.features.observations import observations
from src.models.bicycle import DT, step, world_plan

FRAMES = 65  # five observed frames, then one frame per tick
TICKS = 60
REPLAN = 5


@dataclass(frozen=True)
class Context:
    """What a planner may use at one replanning tick.

    state: (n, 6) rear x, y, yaw, speed, steering and acceleration, in map coordinates.
    history: (n, 5, 3) the five most recent observed ego poses; the last is the current one.
    times: (n, 5) their times in seconds.
    frames: indices of the five box frames that match history; frames[-1] is the current frame.
    boxes, offsets: vehicle rows (id, x, y, yaw, length, width) in map coordinates, with
        offsets[i*65+j] : offsets[i*65+j+1] selecting frame j of clip i. Frames after the
        current one are empty.
    """
    tick: int
    state: np.ndarray
    history: np.ndarray
    times: np.ndarray
    frames: tuple
    boxes: np.ndarray
    offsets: np.ndarray

    @property
    def current(self):
        return self.frames[-1]


def visible(boxes, offsets, upto):
    """Keep frames 0..upto of every clip and empty the rest, preserving the 65-frame layout."""
    counts = np.diff(offsets)
    assert len(counts) % FRAMES == 0, "offsets must describe 65 frames per clip"
    frame = np.tile(np.arange(FRAMES), len(counts)//FRAMES)
    keep_frame = frame <= upto
    rows = np.repeat(keep_frame, counts)
    kept = boxes[offsets[0]:offsets[-1]][rows]
    new_counts = np.where(keep_frame, counts, 0)
    return kept, np.r_[0, np.cumsum(new_counts)]


def run_v2(planner, executor, warm, ts, boxes, offsets, on_plan=None):
    """Replay with planner.plan(context) -> (n, 6, 2) local positions at 0.5 s steps.

    on_plan(state, context, local, tick), if given, may replace the local plan, as in v1.
    """
    n = len(warm)
    history = warm.copy()
    times = ts.copy()
    frames = list(range(5))
    v = np.linalg.norm(history[:, -1, :2]-history[:, -2, :2], axis=1)/(-ts[:, -2])
    state = np.column_stack([warm[:, -1], v, np.zeros((n, 2))])
    trace = [state]
    for tick in range(TICKS):
        if tick % REPLAN == 0:
            if tick:
                history = np.concatenate([history[:, 1:], state[:, None, :3]], 1)
                times = np.column_stack([times[:, 1:], np.full(n, tick*DT)])
                frames = frames[1:]+[4+tick]
            seen, seen_offsets = visible(boxes, offsets, frames[-1])
            context = Context(tick, state.copy(), history.copy(), times.copy(), tuple(frames),
                              seen, seen_offsets)
            local = planner.plan(context)
            if on_plan is not None:
                local = on_plan(state, context, local, tick)
            plan = world_plan(state[:, :3], local)
        state = step(state, executor(state, plan, tick))
        trace.append(state)
    result = np.stack(trace, axis=1)
    assert np.isfinite(result).all()
    return result


class V1Policy:
    """Adapter for a v1 policy with plan(mode, pose, raw, actors).

    After each call, .raw and .actors hold the v1 observations, so a v1 on_plan hook can be
    used as lambda state, ctx, local, tick: hook(state, adapter.raw, local, tick).
    """

    def __init__(self, policy, mode="greedy"):
        self.policy, self.mode = policy, mode
        self.raw = self.actors = None

    def plan(self, context):
        self.raw, self.actors = observations(context.history, context.times, context.boxes,
                                             context.offsets, list(context.frames))
        return self.policy.plan(self.mode, context.state[:, :3], self.raw, self.actors)
