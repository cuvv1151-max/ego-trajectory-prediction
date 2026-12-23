import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v3_reports.v37_adaptive import adaptive_cost, penalties, r, scales, score
from v3_reports.v37_report import contrasts, full, summarize


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((3, 6))
        self.state[:, 3] = [0, 5, 15]
        self.empty = (np.array([], int), np.empty((0, 5)), np.empty((0, 2)))

    def test_empty_and_speed_cap(self):
        road, vehicles = scales(self.state, self.empty, "D3")
        np.testing.assert_allclose(road.ravel(), [1, 1.25, 1.5])
        np.testing.assert_array_equal(vehicles, 1)
        with self.assertRaises(ValueError):
            scales(self.state, self.empty, "other")

    def test_closing_and_separating(self):
        boxes = np.zeros((4, 5))
        boxes[:, 0] = r.mpc.CENTER + np.array([5., 15., 6., 31.])
        vel = np.array([[2., 0.], [0., 0.], [3., 0.], [0., 0.]])
        traffic = np.array([0, 1, 1, 2]), boxes, vel
        road, cars = scales(self.state, traffic, "D2")
        np.testing.assert_array_equal(road, 1)
        np.testing.assert_allclose(cars.ravel(), [1, 1.4, 1])
        np.testing.assert_array_equal(scales(self.state, traffic, "D1")[1], 1)

    def test_joint_cost_and_fixed_weights(self):
        area = SimpleNamespace(outside=lambda xy: xy[..., 1] > 3)
        draws = np.zeros((1, 3, 6, 2))
        draws[0, :, :, 0] = np.arange(1, 7)
        draws[0, 1, :, 1] = 4
        traffic = np.array([0]), np.array([[8., 0., 0., 4., 2.]]), np.zeros((1, 2))
        fixed = penalties(draws, self.state[:1, :3], area, traffic, "M2")
        np.testing.assert_array_equal(adaptive_cost(draws, self.state[:1], area, traffic, "D3"), fixed)
        a, b, c = [adaptive_cost(draws, self.state[1:2], area, traffic, arm)
                   for arm in ("D1", "D2", "D3")]
        self.assertGreater(a[0, 1], fixed[0, 1])
        self.assertGreater(b[0, 0], fixed[0, 0])
        np.testing.assert_allclose(c, a + b - fixed)

    def test_fallback_and_active_row(self):
        draws = np.full((3, 1, 16, 6, 2), np.nan, dtype=np.float32)
        draws[1] = 0
        draws[1, 0, :9, :, 1] = 1
        area = SimpleNamespace(outside=lambda xy: xy[..., 1] > .5)
        local = np.ones((3, 6, 2))
        local[1] = draws[1, 0, 0]
        changes = np.zeros((3, 1), bool)
        with patch("v3_reports.v34_rank.observed_traffic", return_value=self.empty):
            result = score(draws, area, "D3", changes, None)(self.state, None, local, 0)
        np.testing.assert_array_equal(changes[:, 0], [False, True, False])
        np.testing.assert_array_equal(result[1], 0)
        np.testing.assert_array_equal(result[[0, 2]], 1)

    def test_matched_flags_and_interaction(self):
        self.assertEqual(contrasts(10, 8, 7, 5)["interaction"], 0)
        a = np.zeros((len(full.KEYS), 3, 2))
        b = a.copy()
        b[full.KEYS.index("off_map"), :2, 0] = 1
        rows = list(summarize("boston", {"all": np.ones(2, bool)}, np.array([1, 2]), [a,a,a,b]))
        by = {x[1]: x for x in rows if x[3] == "off_map"}
        self.assertEqual(by["D3-M2"][-4:], [0, 2, 0, 1])
        self.assertEqual(by["interaction"][-4:], [""] * 4)
