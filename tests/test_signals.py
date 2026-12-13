import unittest
from unittest.mock import patch
import numpy as np

try:
    import torch
    from src.features.signals import consensus, transition, SignalContext
except ImportError:
    raise unittest.SkipTest("Requires map and PyTorch dependencies")
from src.models.signal_policy import SignalHead


class SignalTest(unittest.TestCase):
    def test_conflict_and_absence(self):
        self.assertEqual(consensus([1, 2]), 0)
        self.assertEqual(consensus([1, 0]), 0)
        self.assertEqual(consensus([2, 2]), 2)
        self.assertEqual(consensus([]), 0)
        self.assertFalse(transition([1, 0, 2, 2]))
        self.assertTrue(transition([0, 1, 2, 2]))
        self.assertFalse(transition([2, 1, 0]))

    @patch("src.features.signals.match")
    def test_no_lookahead_and_ambiguous_lane(self, match):
        obj = SignalContext.__new__(SignalContext)
        obj.present = np.ones((2, 16))
        obj.layers = ({10:np.array([[0., 0.], [20., 0.]])}, {}, [], {})
        obj.stops = {10:([11], 2.)}
        obj.states = {(0, 4, 11):1, (0, 5, 11):2, (1, 4, 11):2}
        match.return_value = np.array([10, 10]), np.zeros((2, 7)), np.array([1, 2]), None
        p = np.array([[5., 0., 0.], [5., 0., 0.]])
        a = obj.features(p, 0)
        np.testing.assert_array_equal(a[0], [1, 13, 1, 0, 0, 0, 0])
        self.assertFalse(a[1].any())
        np.testing.assert_array_equal(obj.features(p, 1)[0], [1, 13, 0, 1, 1, 0, 0])
        obj.states[(0, 5, 11)] = 1
        np.testing.assert_array_equal(a, obj.features(p, 0))

    def test_fallback_and_distance_control(self):
        pred = torch.ones(4, 4, 6, 2)
        logits = torch.zeros(4, 4)
        speed = torch.tensor([.1, .1, .5, .1])
        x = torch.tensor([[1., 8, 1, 0, 0, 0, 0], [1., 8, 0, 1, 1, 0, 0],
                          [1., 8, 1, 0, 0, 0, 0], [1., 8, 0, 0, 0, 0, 1]])
        for name in ("light", "distance"):
            head = SignalHead(name)
            torch.testing.assert_close(head(logits, pred, speed, x), logits)
            with torch.no_grad():
                head.weight.fill_(.1)
            v = head(logits, pred, speed, x)
            torch.testing.assert_close(v[2:], logits[2:])
            self.assertEqual(torch.equal(v[0], v[1]), name == "distance")
