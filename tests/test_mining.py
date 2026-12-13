import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")
from experiments.mine_events import spaced, lead_departure
from src.models.mined_policy import LowSpeedHead, design


class MiningTest(unittest.TestCase):
    def test_priority_and_drive_separation(self):
        ts = np.array([0, 500000, 6000000, 6500000, 0])
        parents = np.array(["a", "a", "a", "a", "b"])
        priority = np.array([3, 1, 3, 3, 3])
        keep = spaced(np.ones(5, bool), parents, ts, priority)
        np.testing.assert_array_equal(keep, [1, 3, 4])

    def test_track_and_history(self):
        x = np.zeros((4, 21))
        x[:, 8:12] = .5
        x[:, 12:14] = [1, 10]
        a = np.zeros((4, 5, 5, 5))
        a[:, 0, :, 4] = 1
        a[:, 0, :, 0] = np.array([9, 9, 9, 9, 10]) / 40
        a[1, 0, 0, 4] = 0
        x[2, 13] = 12
        a[3, 0, 0, 0] = 8 / 40
        np.testing.assert_array_equal(lead_departure(x, a), [True, False, False, False])

    def test_identity_and_gate(self):
        obs = torch.zeros(3, 4, 35)
        obs[:, :, 17] = torch.log1p(torch.tensor([.1, .5, 1.]))[:, None]
        pred = torch.zeros(3, 4, 6, 2)
        pred[:, 1, -1, 0] = 3
        terms = design(obs, pred, torch.zeros(3, 7))
        net = LowSpeedHead()
        scores = torch.randn(3, 4)
        torch.testing.assert_close(net(scores, terms), scores)
        with torch.no_grad():
            net.weight.fill_(1.)
        out = net(scores, terms)
        torch.testing.assert_close(out[1:], scores[1:])
        self.assertGreater(out[0, 1], scores[0, 1])
