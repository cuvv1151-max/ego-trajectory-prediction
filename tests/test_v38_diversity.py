import unittest
import numpy as np

from v3_reports.v38_diversity import measure
from v3_reports.v38_draws import initial


class DiversityTests(unittest.TestCase):
    def setUp(self):
        self.d = np.zeros((1, 16, 6, 2), dtype=np.float32)
        self.a = np.zeros((1, 16))
        self.w = np.array([[1.5]])

    def test_same_candidates(self):
        vals = measure(self.d, self.a+1, self.a, self.w, self.w)
        np.testing.assert_array_equal(vals, 0)

    def test_unordered_pairs(self):
        self.d[:, 0, :, 1] = 8.
        vals = measure(self.d, self.a, self.a, self.w, self.w)
        np.testing.assert_allclose(vals[0, :4], [1, 1, 8, 8])

    def test_change_in_winner(self):
        self.d[:, 9:, :, 0] = 10.
        self.a[:, :9] = 1.
        vals = measure(self.d, self.a, self.a*0, self.w, self.w)
        np.testing.assert_array_equal(vals[0, 4:], [1,0,1,0,1,0,1])

    def test_hide_future(self):
        d = dict(poses=np.zeros((1,65,3)), times=np.arange(-4,61)[None] * .5,
                 boxes=np.zeros((65,6)), offsets=np.arange(66))
        d["poses"][0, 5:, :] = np.nan
        d["boxes"][5:] = np.nan
        ctx = initial(d)
        self.assertEqual(len(ctx.boxes), 5)
        self.assertTrue(np.isfinite(ctx.history).all())
        self.assertTrue(np.isfinite(ctx.boxes).all())

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            measure(self.d[:, :15], self.a, self.a, self.w, self.w)
