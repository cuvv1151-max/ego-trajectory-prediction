"""A trained v2 planner as a run_v2 planner (docs/v2_dev.md).

At every planning tick the context becomes vehicle, lane and traffic light tokens, exactly as the
training samples were built (src/datasets/v2_samples.py), and the model predicts the 3 s plan.
A diffusion model (P2) draws `samples` plans per clip from starting noise keyed by (seed, clip,
tick), so a replay is repeatable, and plans with the only sample or the medoid of several, or,
given a go threshold (P2c), with src/models/v2_diffusion.py gated. HybridPlanner (P2d) lets
v1's planner decide starts below 2/3 m/s and the diffusion planner drive.
"""
from time import time

import numpy as np
import torch

from src.datasets.scene_context import map_tokens, scene_tokens
from src.models.v2_diffusion import DiffusionPlanner, choose, gated, hybrid, sample_rows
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

    def inputs(self, context):
        start = time()
        scene = scene_tokens(context, K)
        lanes = map_tokens(context, self.index, self.lights, self.routes, M)
        n = len(context.state)
        samples = dict(ego=scene.ego, times=scene.times, speed=scene.speed, agents=scene.agents,
                       agent_mask=scene.mask, segments=lanes.segments.astype(np.int32),
                       lane_flags=lanes.attributes.astype(np.uint8), pose=context.history[:, -1],
                       target=np.zeros((n, 6, 2), np.float32))
        self.seconds_tokens += time() - start
        return samples

    def draw(self, context):
        """A diffusion model's samples (n, samples, 6, 2) and the ego speed (n,)."""
        samples = self.inputs(context)
        start = time()
        keys = [(self.seed, i, context.tick) for i in range(len(context.state))]
        many = sample_rows(self.model, samples, self.index, self.routes is not None, keys, self.samples, self.chunk)
        self.seconds_model += time() - start
        return many, samples["speed"]

    def plan(self, context):
        if isinstance(self.model, DiffusionPlanner):
            many, speed = self.draw(context)
            plan = choose(many) if self.gate is None else gated(many, speed, self.gate)
        else:
            samples = self.inputs(context)
            start = time()
            plan = predict(self.model, samples, self.index, self.routes is not None, self.chunk)
            self.seconds_model += time() - start
        return plan.astype(float)


class HybridPlanner:
    """v1's planner decides starts below 2/3 m/s and the diffusion planner drives (P2d).

    v1 is a run_v2 planner such as runner_v2.V1Policy, called at every tick; v2 is a V2Planner
    with a diffusion model; mode is "gate" (HG) or "switch" (HS), see v2_diffusion.hybrid."""

    def __init__(self, v1, v2, mode):
        assert isinstance(v2.model, DiffusionPlanner)
        self.v1, self.v2, self.mode = v1, v2, mode
        self.seconds_v1 = 0.

    @property
    def seconds_tokens(self):
        return self.v2.seconds_tokens

    @property
    def seconds_model(self):
        return self.v2.seconds_model

    def plan(self, context):
        start = time()
        first = np.asarray(self.v1.plan(context), float)
        self.seconds_v1 += time() - start
        many, speed = self.v2.draw(context)
        return hybrid(first, many, speed, self.mode).astype(float)
