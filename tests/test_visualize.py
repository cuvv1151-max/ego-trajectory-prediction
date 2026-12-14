import unittest
import numpy as np

from src.visualization.replay import project, ego_center, tick_info


class ReplayViewTests(unittest.TestCase):
    def test_heading_invariant_view_and_scale(self):
        a = project([[1, 0], [6, 0]], np.zeros(3))
        b = project([[2, 5], [2, 10]], np.array([2, 4, np.pi/2]))
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(np.linalg.norm(a[1]-a[0]), 120)

    def test_body_center_uses_rear_axle_offset(self):
        np.testing.assert_allclose(ego_center(np.array([2, 3, np.pi/2])), [2, 4.4, np.pi/2])

    def test_candidate_id_follows_actor_between_replans(self):
        boxes = np.zeros((65, 6))
        boxes[:, 0] = 22
        boxes[:, 1] = np.arange(65)
        d = dict(offsets=np.arange(66), boxes=boxes, leads=np.zeros((12, 3)),
                 trace=np.zeros((61, 6)))
        d["leads"][0] = [1, 4, 0]
        step, rows, key = tick_info(d, 4)
        self.assertEqual((step, rows[0, 1], key), (0, 8, 22))
        self.assertIsNone(tick_info(d, 5)[2])
        self.assertEqual(tick_info(d, 60)[0], 11)
        self.assertEqual(tick_info(d, 60)[1][0, 1], 64)

