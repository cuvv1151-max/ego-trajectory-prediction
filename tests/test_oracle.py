import unittest
import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from experiments.audit_oracle import coverage, response
from experiments.oracle_replay import choices, targets


class OracleTests(unittest.TestCase):
    def test_relative_origin_and_horizon(self):
        origin = np.array([[100., -23.]])
        world = np.broadcast_to(origin[0], (1, 12, 4, 6, 2)).copy()
        world[0, 11, 0, 1, 0] += 4
        world[0, 10, 1, 1, 1] -= 2
        offer, chosen = coverage(world, origin, np.zeros((1, 12), int))
        np.testing.assert_array_equal(np.flatnonzero(offer), [10])
        self.assertFalse(chosen.any())

    def test_future_is_diagnostic_only(self):
        world = np.zeros((1, 4, 6, 2))
        world[0, 2, 0] = 1
        world[0, 2, 1:] = 99
        truth = np.ones((1, 12, 2))
        action = np.array([1])
        self.assertEqual(choices(world, truth, 11, action, "v3")[0].item(), 1)
        self.assertEqual(choices(world, truth, 11, action, "oracle")[0].item(), 2)
        self.assertEqual(choices(world, truth, 0, action, "oracle")[0].item(), 0)

    def test_irregular_reference(self):
        t = np.array([[0., .48, 5.96]])
        poses = np.stack([t, t, t], axis=-1)
        np.testing.assert_allclose(targets(t, poses)[0, [0, -1], 0], [.5, 5.96])

    def test_controller_uses_near_term_target(self):
        world = np.zeros((1, 12, 4, 6, 2))
        world[:, :, 1, -1, 0] = 4
        trace = np.zeros((1, 61, 6))
        pick = np.zeros((1, 12), int)
        np.testing.assert_allclose(response(trace, world, pick), 0.)
        world[:, :, 2, 1, 0] = 1
        self.assertTrue((response(trace, world, pick) > 0).all())
