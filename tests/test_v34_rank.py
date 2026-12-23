import unittest
from types import SimpleNamespace

import numpy as np

from v3_reports.v34_rank import observed_traffic, penalties


class RankTests(unittest.TestCase):
    def test_past_frames_after_replanning(self):
        # Current frame 14, previous observation at frame 9, not frame 4.
        times = np.arange(65, dtype=float)[None] / 10
        boxes = np.array([[1, x, 0, 0, 4, 2] for x in [50, 1, 3]], float)
        counts = np.zeros(65, int)
        counts[[4, 9, 14]] = 1
        ctx = SimpleNamespace(tick=10, current=14, offsets=np.r_[0, counts.cumsum()], boxes=boxes)
        for future in (100., -10.):
            times[:, 15:] = future
            np.testing.assert_allclose(observed_traffic(ctx, times)[2], [[4., 0.]])

    def test_cost_components(self):
        area = SimpleNamespace(outside=lambda xy: xy[..., 1] > 3)
        pose = np.zeros((1, 3))
        draws = np.zeros((1, 3, 6, 2))
        draws[0, :, :, 0] = np.arange(1, 7)
        draws[0, 1, :, 1] = 4
        draws[0, 2, :, 0] = 0
        traffic = np.array([0]), np.array([[8., 0., 0., 4., 2.]]), np.zeros((1, 2))
        a, b, c = [penalties(draws, pose, area, traffic, m) for m in ("M1","M2","M3")]
        np.testing.assert_array_equal(a, [[0, 4, 0]])
        self.assertGreater(b[0, 0], 0)
        self.assertEqual(b[0, 1], a[0, 1])
        self.assertGreater(c[0, 2], b[0, 2])
