import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")
from experiments.train_departures import departures, weights


class DepartureTests(unittest.TestCase):
    def test_peak_and_hold(self):
        xy = np.zeros((3, 4, 2)) + 10.
        xy[:, 1, 0] += [2., 1.999, 3.]
        np.testing.assert_array_equal(departures(np.array([True, True, False]), xy),
                                      [True, False, False])
        xy[0, 0] = np.nan
        with self.assertRaises(ValueError):
            departures(np.ones(3, bool), xy)

    def test_matched_budget(self):
        low = torch.tensor([[True, True, True], [False, True, True]])
        hold = torch.tensor([True, True, False])
        hard = torch.tensor([True, False, False])
        w = weights(low, hold, hard)
        torch.testing.assert_close(w["roll_hard"], torch.tensor([[3., 1., 1.], [0., 1., 1.]]))
        torch.testing.assert_close(w["roll_hard"].sum(), w["roll_uniform"].sum())
        self.assertEqual(w["roll_uniform"][1, 2], 1.)
        with self.assertRaises(ValueError):
            weights(low, hard, hold)

    def test_no_errors(self):
        low = torch.tensor([[True, False]])
        empty = torch.zeros(2, dtype=torch.bool)
        for w in weights(low, empty, empty).values():
            torch.testing.assert_close(w, low.float())
