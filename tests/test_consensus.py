import unittest
import numpy as np
from src.models.consensus import combine


class ConsensusTest(unittest.TestCase):
    def test_outlier_and_batch_independence(self):
        p = np.zeros((2, 3, 6, 2))
        p[:, :, :, 0] = np.array([[0., 1., 14.], [4., 0., 2.]])[:, :, None]
        np.testing.assert_allclose(combine(p, "medoid"), p[[0, 1], [1, 2]])
        np.testing.assert_allclose(combine(p, "mean")[:, 0, 0], [5., 2.])
        np.testing.assert_allclose(combine(p[:, ::-1], "medoid"), combine(p, "medoid"))

    def test_uses_all_steps(self):
        p = np.zeros((1, 3, 6, 2))
        p[0, 0, :-1, 1] = 15
        p[0, 1, :-1, 1] = 1
        np.testing.assert_allclose(combine(p, "medoid"), p[:, 1])

    def test_tie_and_invalid_input(self):
        p = np.zeros((1, 2, 6, 2))
        p[:, 1] = 1
        np.testing.assert_array_equal(combine(p, "medoid"), p[:, 0])
        with self.assertRaises(ValueError):
            combine(p, "unknown")
        with self.assertRaises(ValueError):
            combine(p[:, :0], "mean")
        p[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            combine(p, "medoid")
