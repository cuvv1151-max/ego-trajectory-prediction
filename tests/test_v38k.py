import unittest
from types import SimpleNamespace

import numpy as np

from v3_reports.v38k_margin import BAND, WEIGHT, gaps, mpc, near_cost, separation


class MarginTest(unittest.TestCase):
    def test_rotated(self):
        rng = np.random.default_rng(37)
        ego = rng.normal(size=(2048, 3))
        box = rng.uniform(-5, 5, (2048, 5))
        box[:, 3:] = rng.uniform(.3, 6, (2048, 2))
        np.testing.assert_array_equal(separation(ego, box, 4., 2.) <= 0,
                                      mpc.overlaps(ego, box, 4., 2.))

    def test_touch(self):
        box = np.array([mpc.CENTER, 2., 0., 4., 2.])
        self.assertEqual(separation(np.zeros(3), box, 4., 2.), 0.)

    def test_band(self):
        values = np.array([-1., 0., BAND/2, BAND, np.inf])
        costs = near_cost(np.repeat(values[:, None], mpc.HORIZON, axis=1))
        np.testing.assert_allclose(costs, WEIGHT*mpc.DISCOUNT.sum()*np.array([1,1,.25,0,0]))

    def test_empty(self):
        ctrl = SimpleNamespace(prediction="cv", skip_faster=True, margin=0.)
        rows = (np.zeros(0, int), np.empty((0, 5)), np.empty((0, 2)))
        g = gaps(ctrl, np.zeros((2, 4)), np.zeros((2, 3, mpc.HORIZON, 4)), rows)
        self.assertTrue(np.isposinf(g).all())
        np.testing.assert_array_equal(near_cost(g), np.zeros((2, 3)))
