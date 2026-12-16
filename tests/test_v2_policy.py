import unittest

import numpy as np
import torch

from src.datasets.scene_context import MapIndex
from src.datasets.v2_samples import build, logged_context
from src.models.v2_planner import RegressionPlanner, predict
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import run_v2
from src.simulation.v2_policy import V2Planner
from tests.test_scene_context import LINES
from tests.test_v2_samples import logged

GROUPS = {1: 10, 2: 10, 3: 30, -7: -70}


class Planner(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = RegressionPlanner(16, 1, 2, 0.).eval()
        self.index = MapIndex.build(LINES, GROUPS)
        self.d, _ = logged(n=5, seed=7)
        self.routes = [(10,), (), (30, -70), (10, 30), (-70,)]

    def test_plans_match_the_training_samples(self):
        """At a logged context the replay planner sees exactly what a training sample holds."""
        for routes in (self.routes, None):
            planner = V2Planner(self.model, self.index, routes=routes, chunk=2)
            plan = planner.plan(logged_context(self.d, 10))
            samples = build(self.d, self.index, routes=routes, ticks=(10,))
            expected = predict(self.model, samples, self.index, routes is not None)
            np.testing.assert_allclose(plan, expected, atol=1e-5)

    def test_closed_loop_replay(self):
        trace = run_v2(V2Planner(self.model, self.index, routes=self.routes), Pursuit(),
                       self.d["poses"][:, :5], self.d["times"][:, :5], self.d["boxes"], self.d["offsets"])
        self.assertEqual(trace.shape, (5, 61, 6))
        self.assertTrue(np.isfinite(trace).all())


if __name__ == "__main__":
    unittest.main()
