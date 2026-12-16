"""Open-loop training samples for v2 planners, from v1 replay caches (docs/v2_dev.md).

A sample is the scene at one planning tick of a clip, as the logged drive saw it, with the
logged ego positions over the next 3 s as the target. The context is the one run_v2 would
build at that tick if the ego had followed the log: the same five box frames, with every
later frame removed. Ticks 0 to 30 have a full 3 s of logged future inside the 6 s clip.
"""
import numpy as np

from src.datasets.replay import logged_xy
from src.datasets.scene_context import map_tokens, scene_tokens
from src.simulation.runner_v2 import REPLAN, Context, visible

TICKS = tuple(range(0, 31, REPLAN))


def frames_at(tick):
    """The five box frames run_v2 hands the planner at this tick."""
    frames = list(range(5))
    for t in range(REPLAN, tick + 1, REPLAN):
        frames = frames[1:] + [4 + t]
    return tuple(frames)


def logged_context(d, tick):
    """The context at tick for an ego that followed its log.

    Speed is computed as run_v2 computes it at tick 0, from the last two observed poses; at later
    ticks it comes from the logged poses 0.1 s apart.
    """
    frames = frames_at(tick)
    poses, times = d["poses"], d["times"]
    history, stamps = poses[:, frames], times[:, frames]
    now = 4 + tick
    if tick == 0:
        speed = np.linalg.norm(history[:, -1, :2] - history[:, -2, :2], axis=1)/(-stamps[:, -2])
    else:
        speed = np.linalg.norm(poses[:, now, :2] - poses[:, now-1, :2], axis=1)/(times[:, now] - times[:, now-1])
    state = np.column_stack([history[:, -1], speed, np.zeros((len(poses), 2))])
    return Context(tick, state, history.copy(), stamps.copy(), frames, *visible(d["boxes"], d["offsets"], now))


def build(d, index, lights=None, routes=None, ticks=TICKS, k=48, m=176):
    """Samples for every clip of d at each tick, as arrays with one row per sample."""
    parts = {key: [] for key in ("ego", "times", "speed", "agents", "agent_mask", "segments",
                                 "lane_flags", "pose", "target", "clip", "tick")}
    for tick in ticks:
        context = logged_context(d, tick)
        scene = scene_tokens(context, k)
        lanes = map_tokens(context, index, lights, routes, m)
        n = len(context.state)
        for key, value in (("ego", scene.ego), ("times", scene.times), ("speed", scene.speed),
                           ("agents", scene.agents), ("agent_mask", scene.mask),
                           ("segments", lanes.segments.astype(np.int32)),
                           ("lane_flags", lanes.attributes.astype(np.uint8)),
                           ("pose", context.history[:, -1]),
                           ("target", logged_xy(d["times"], d["poses"], 4 + tick).astype(np.float32)),
                           ("clip", np.arange(n, dtype=np.int32)), ("tick", np.full(n, tick, np.int16))):
            parts[key].append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}
