import unittest
import numpy as np
from src.features.motion import features
from src.evaluation.metrics import displacement
from src.features.interaction import candidates_at


class TestTrajectory(unittest.TestCase):
    def test_window_and_future_isolation(self):
        samples = {"a": [(i, str(i)) for i in range(11)]}
        poses = {str(i): ([i, 0], 0, 500000 * i) for i in range(11)}
        cars = {str(i): {"front": [i + 10, 0]} for i in range(11)}
        a = features(samples, poses, cars)
        self.assertEqual(a["X"].shape, (1, 21))
        np.testing.assert_allclose(a["B"], a["Y"])
        self.assertEqual(a["lead"][0], "front")
        poses["9"] = ([90, 0], 0, 4500000)
        b = features(samples, poses, cars)
        np.testing.assert_array_equal(a["X"], b["X"])
        self.assertGreater(displacement(a["Y"], b["Y"]).sum(), 0)

    def test_candidate_boundaries(self):
        candidates = candidates_at(
            {"a": [8, 1], "b": [40, 0], "c": [2, 2], "d": [-2, 0]},
            np.zeros(2),
            np.eye(2),
        )
        self.assertEqual(candidates, [(8, 1, "a")])
