import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v3_reports.v34_rank import penalties
from v3_reports.v36_ablation import ZeroMap, score
from v3_reports.v36_report import contrasts, summarize, full


class AblationTests(unittest.TestCase):
    def test_isolated_costs_sum_to_m2(self):
        area = SimpleNamespace(outside=lambda xy: xy[..., 1] > 3)
        pose = np.zeros((1, 3))
        draws = np.zeros((1, 3, 6, 2))
        draws[0, :, :, 0] = np.arange(1, 7)
        draws[0, 1, :, 1] = 4
        traffic = np.array([0]), np.array([[8., 0., 0., 4., 2.]]), np.zeros((1, 2))
        a = penalties(draws, pose, area, traffic, "M1")
        b = penalties(draws, pose, ZeroMap(), traffic, "M2")
        self.assertGreater(b[0, 0], 0)
        self.assertEqual(b[0, 1], 0)
        np.testing.assert_array_equal(a + b, penalties(draws, pose, area, traffic, "M2"))

    def test_routing(self):
        area = object()
        with patch("v3_reports.v36_ablation.rerank") as rank:
            score(None, area, "A1", None, None)
            self.assertEqual(rank.call_args.args[1:3], (area, "M1"))
            score(None, area, "A2", None, None)
            self.assertIsInstance(rank.call_args.args[1], ZeroMap)
            self.assertEqual(rank.call_args.args[2], "M2")
            with self.assertRaises(ValueError):
                score(None, area, "M3", None, None)

    def test_factorial(self):
        self.assertEqual(contrasts(10, 7, 8, 5)["interaction"], 0)
        self.assertEqual(contrasts(10, 7, 8, 4)["interaction"], -1)

    def test_clip_pairing_and_flags(self):
        a = np.zeros((len(full.KEYS), 3, 2))
        b = a.copy()
        b[full.KEYS.index("overlap"), :2, 0] = 1
        rows = list(summarize("boston", {"all": np.ones(2, bool)},
                              np.array([0, 1]), [a, a, a, b]))
        summary = {x[1]: x for x in rows if x[3] == "overlap"}
        self.assertAlmostEqual(summary["combined"][6], 1/3)
        self.assertEqual(summary["combined"][-4:], [0, 2, 0, 1])
        self.assertEqual(summary["interaction"][-4:], [""] * 4)
