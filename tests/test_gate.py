import unittest
import numpy as np
from src.models.learned_gate import inputs, weight, fit, risk


class GateTests(unittest.TestCase):
    def example(self, ids, points):
        return inputs([0] * 4, points, np.arange(5) * 500000, [1, 0], ids)

    def test_missing(self):
        x = self.example([""] * 5, [None] * 5)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x[9])

    def test_switch(self):
        points = [[k, 0] for k in range(5)]
        self.assertTrue(self.example(["a"] * 5, points)[9])
        self.assertFalse(self.example(["b"] + ["a"] * 4, points)[9])
        self.assertFalse(self.example(["a"] * 5, points[::-1])[9])

    def test_boundary(self):
        v = np.array([[0, 0], [0, 0.05], [0.5, 0], [0, 0]])
        np.testing.assert_array_equal(
            weight(v, np.array([0, 0, 0, 0.05]), 1, 0.05), [0, 1, 1, 1]
        )

    def test_logistic(self):
        x = np.arange(10.0)[:, None]
        p = risk(x, fit(x, (x[:, 0] > 5).astype(float)))
        self.assertTrue(np.all(np.diff(p) > 0))
