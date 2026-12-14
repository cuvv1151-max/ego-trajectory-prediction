import unittest
import numpy as np
from experiments.history55 import features, choose, fit, scores


class StartGateTests(unittest.TestCase):
    def test_history_and_relative_velocity(self):
        x = np.zeros((2, 21))
        x[:, 8:12] = [.5, .5, .4, .6]
        x[1, 0:8:2] = [-1., -1., -.1, -.06]
        x[1, 12:17] = [1, 10, -.2, 1, .6]
        a = features(x)
        np.testing.assert_allclose(a[:, 2], [2., 1.])
        np.testing.assert_allclose(a[:, 10], [0., .7])
        np.testing.assert_array_equal(a[:, 11], [0, 1])
        x[1, 15] = 0
        self.assertEqual(features(x)[1, 10], 0)

    def test_guard_and_strict_cutoff(self):
        gate = dict(egomu=np.zeros(5), egosd=np.ones(5),
                    egob=np.zeros(6), egocut=np.array([.49, .5]))
        x = np.zeros((3, 14))
        x[:, 0] = [0, .499, .5]
        np.testing.assert_array_equal(choose(x, gate, "ego"), [True, True, False])
        self.assertFalse(choose(x, gate, "ego", 1).any())
        x[:, 5:] = 100
        np.testing.assert_allclose(scores(x, gate, "ego"), .5)

    def test_train_quantiles_and_constant_features(self):
        x = np.zeros((400, 5))
        x[:, 0] = np.linspace(0, .49, len(x))
        y = (x[:, 0] > .3).astype(float)
        gate = dict(zip(("egomu","egosd","egob","egocut"), fit(x, y)))
        p = scores(x, gate, "ego")
        self.assertTrue(np.isfinite(p).all())
        self.assertGreater(p[-1], p[0])
        for i, budget in enumerate((.02, .005)):
            self.assertLessEqual(choose(x[y == 0], gate, "ego", i).mean(), budget)
