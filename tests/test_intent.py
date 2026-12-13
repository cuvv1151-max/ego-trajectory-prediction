import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from src.models.intent import IntentNet, intent_class, reweight
from experiments.train_intent import targets
from experiments.evaluate_intent import classification


class IntentTest(unittest.TestCase):
    def test_boundaries(self):
        y = intent_class(torch.tensor([.0, .3, .49, .5]), torch.tensor([.5, 2., 1., .0]))
        self.assertEqual(y.tolist(), [0, 1, 2, 3])

    def test_future_changes_label_only_within_window(self):
        d = dict(poses=np.zeros((2, 65, 3)), times=np.tile(np.arange(65)*.1, (2, 1)))
        d["poses"][0, 34, 0] = 3.
        d["poses"][1, 35, 0] = 3.
        speed, y = targets(d, [[0, 1, 2, 3, 4]])
        self.assertEqual(y.tolist(), [1, 0])
        self.assertEqual(speed.tolist(), [0., 0.])

    def test_permutation_and_shared_gradient(self):
        torch.manual_seed(17)
        model = IntentNet(20)
        x, p, v = torch.randn(5, 4, 20), torch.randn(5, 4), torch.rand(5)
        scores, logits = model(x, p, v)
        perm, other = model(x.flip(1), p.flip(1), v)
        torch.testing.assert_close(scores.flip(1), perm)
        torch.testing.assert_close(logits, other)
        logits.square().sum().backward()
        self.assertGreater(model.actor[0].weight.grad.norm().item(), 0)

    def test_fusion_respects_speed_and_motion(self):
        pred = torch.zeros(2, 4, 6, 2)
        pred[:, 1, -1, 0] = 2
        pred[:, 2, -1, 1] = 1
        scores = torch.zeros(2, 4)
        out = reweight(scores, torch.tensor([[4., 1., 2., 0.]]).repeat(2, 1),
                       pred, torch.tensor([.4, .5]))
        self.assertGreater(out[0, 0], out[0, 2])
        self.assertGreater(out[0, 2], out[0, 1])
        torch.testing.assert_close(out[1], scores[1])

    def test_missing_predictions(self):
        cm, metrics = classification(np.arange(4), np.zeros(4, dtype=int))
        self.assertEqual(cm.sum(), 4)
        np.testing.assert_allclose(metrics[0], [.25, 1., .4])
        np.testing.assert_allclose(metrics[1:], 0.)
