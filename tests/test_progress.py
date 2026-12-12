import unittest
import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("requires PyTorch")

from experiments.train_ppo import progress_term, WEIGHTS
from experiments.evaluate_progress import groups


class ProgressTest(unittest.TestCase):
    def test_forward_cap_reverse_sideways_and_stop(self):
        ref = np.array([[[0, 2], [1, 0], [0, 1], [0, 0], [1, 0]]])
        disp = np.array([[[0, 4], [-2, 0], [2, 0], [5, 2], [.4, 0]]])
        np.testing.assert_allclose(progress_term(disp, ref), [[2, -1, 0, 0, .4]])
        self.assertEqual(WEIGHTS["ppo_v2"], 4 * WEIGHTS["ppo"])

    def test_initial_speed_and_peak_boundaries(self):
        poses = np.zeros((4, 65, 3))
        times = np.zeros((4, 65))
        times[:, 3] = -.5
        poses[3, 3, 0] = -.25
        poses[:, 20, 1] = [2, .5, 1, 0]
        masks = groups(dict(poses=poses, times=times))
        for i, name in enumerate(("start", "hold", "creep", "moving")):
            np.testing.assert_array_equal(np.flatnonzero(masks[name]), [i])
        self.assertTrue(masks["all"].all())
