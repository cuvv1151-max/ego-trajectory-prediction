"""G computed lazily (docs/v2_dev.md, "P5b plan"): each clip runs only the planner it uses.

G (results/v2_g_freeze.json, src/simulation/v2_policy.py HybridPlanner in mode "switch") calls
R0's planner and draws sixteen diffusion samples for every clip at every tick, then keeps R0's
plan below 2/3 m/s and the medoid of the samples otherwise. R0's planner keeps no state between
calls that changes its plans: its start gate is chosen from the current observation alone and
its lists only record. The samples depend only on the scene and their key (seed, clip, tick).
So computing, for each clip, only the plan G keeps gives G's plans, up to floating-point effects
of batching different sets of clips together.
"""
from time import time

import numpy as np

from src.datasets.scene_context import map_tokens, scene_tokens
from src.models.v2_diffusion import choose, sample_rows
from src.simulation.runner_v2 import FRAMES, Context

K, M = 48, 176  # as in src/simulation/v2_policy.py


class Rows:
    """Traffic lights of the clips in rows, read with those clips numbered from zero."""

    def __init__(self, lights, rows):
        self.lights, self.rows = lights, rows

    def at(self, clip, frame, connector):
        return self.lights.at(int(self.rows[clip]), frame, connector)


def subset(context, rows):
    """The context of the clips in rows, numbered from zero, with their boxes."""
    rows = np.asarray(rows, int)
    counts = np.diff(context.offsets).reshape(-1, FRAMES)[rows]
    starts = context.offsets[rows*FRAMES]
    pieces = [context.boxes[a:a + c] for a, c in zip(starts, counts.sum(1))]
    boxes = np.concatenate(pieces) if pieces else context.boxes[:0]
    return Context(context.tick, context.state[rows], context.history[rows], context.times[rows], context.frames,
                   boxes, np.r_[0, np.cumsum(counts.ravel())])


class LazyHybrid:
    """G's plans: R0's plan below speed slow, the medoid of sixteen diffusion samples otherwise.

    v1 is a run_v2 planner such as runner_v2.V1Policy; model, index, lights, routes and seed are
    as for V2Planner with the route variant."""

    def __init__(self, v1, model, index, lights=None, routes=None, seed=0, samples=16, slow=2/3, chunk=512):
        self.v1, self.model, self.index, self.lights, self.routes = v1, model, index, lights, routes
        self.seed, self.samples, self.slow, self.chunk = seed, samples, slow, chunk
        self.seconds_v1 = self.seconds_tokens = self.seconds_model = 0.

    def plan(self, context):
        n = len(context.state)
        low = context.state[:, 3].astype(np.float32) < self.slow
        out = np.zeros((n, 6, 2), np.float32)
        rows = np.flatnonzero(low)
        if len(rows):
            start = time()
            out[rows] = np.asarray(self.v1.plan(subset(context, rows)), np.float32)
            self.seconds_v1 += time() - start
        rows = np.flatnonzero(~low)
        if len(rows):
            start = time()
            sub = subset(context, rows)
            scene = scene_tokens(sub, K)
            lights = None if self.lights is None else Rows(self.lights, rows)
            routes = None if self.routes is None else [self.routes[r] for r in rows]
            lanes = map_tokens(sub, self.index, lights, routes, M)
            samples = dict(ego=scene.ego, times=scene.times, speed=scene.speed, agents=scene.agents,
                           agent_mask=scene.mask, segments=lanes.segments.astype(np.int32),
                           lane_flags=lanes.attributes.astype(np.uint8), pose=sub.history[:, -1],
                           target=np.zeros((len(rows), 6, 2), np.float32))
            middle = time()
            keys = [(self.seed, int(r), context.tick) for r in rows]
            many = sample_rows(self.model, samples, self.index, self.routes is not None, keys, self.samples, self.chunk)
            out[rows] = choose(many)
            self.seconds_tokens += middle - start
            self.seconds_model += time() - middle
        return out.astype(float)
