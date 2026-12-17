"""A trained v2 planner as a run_v2 planner (docs/v2_dev.md).

At every planning tick the context becomes vehicle, lane and traffic light tokens, exactly as the
training samples were built (src/datasets/v2_samples.py), and the model predicts the 3 s plan.
A diffusion model (P2) draws `samples` plans per clip from starting noise keyed by (seed, clip,
tick), so a replay is repeatable, and plans with the only sample or the medoid of several, or,
given a go threshold (P2c), with src/models/v2_diffusion.py gated.
"""
from time import time

import numpy as np
import torch

from src.datasets.scene_context import map_tokens, scene_tokens
from src.models.v2_diffusion import DiffusionPlanner, choose, gated, sample_rows
from src.models.v2_planner import RegressionPlanner, predict

K, M = 48, 176


def load_model(path):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    c = saved["config"]
    if saved.get("head", "regression") == "diffusion":
        model = DiffusionPlanner(c["width"], c["layers"], c["heads"], c["dropout"], c["denoiser_layers"])
    else:
        model = RegressionPlanner(c["width"], c["layers"], c["heads"], c["dropout"])
    model.load_state_dict(saved["state"])
    return model.eval(), saved


class V2Planner:
    """plan(context) -> (n, 6, 2) local positions. routes=None is the route-free variant.

    samples, seed and gate (a go threshold) are used by diffusion models only."""

    def __init__(self, model, index, lights=None, routes=None, chunk=512, samples=1, seed=0, gate=None):
        self.model, self.index, self.lights, self.routes, self.chunk = model, index, lights, routes, chunk
        self.samples, self.seed, self.gate = samples, seed, gate
        self.seconds_tokens = self.seconds_model = 0.

    def plan(self, context):
        start = time()
        scene = scene_tokens(context, K)
        lanes = map_tokens(context, self.index, self.lights, self.routes, M)
        n = len(context.state)
        samples = dict(ego=scene.ego, times=scene.times, speed=scene.speed, agents=scene.agents,
                       agent_mask=scene.mask, segments=lanes.segments.astype(np.int32),
                       lane_flags=lanes.attributes.astype(np.uint8), pose=context.history[:, -1],
                       target=np.zeros((n, 6, 2), np.float32))
        middle = time()
        route = self.routes is not None
        if isinstance(self.model, DiffusionPlanner):
            keys = [(self.seed, i, context.tick) for i in range(n)]
            many = sample_rows(self.model, samples, self.index, route, keys, self.samples, self.chunk)
            plan = choose(many) if self.gate is None else gated(many, samples["speed"], self.gate)
        else:
            plan = predict(self.model, samples, self.index, route, self.chunk)
        self.seconds_tokens += middle - start
        self.seconds_model += time() - middle
        return plan.astype(float)
