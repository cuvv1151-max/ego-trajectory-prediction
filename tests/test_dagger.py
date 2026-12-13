import unittest
from types import SimpleNamespace
import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from experiments.train_dagger import Collector, SEEDS, slow_ids, join
from experiments.audit_dagger import first_crossing


class DAggerTests(unittest.TestCase):
    def test_initial_speed_only(self):
        p = np.zeros((2, 65, 3))
        p[0, 5:, 0] = 20.
        p[1, 3, 1] = .25
        t = np.zeros((2, 65))
        t[:, 3] = -.5
        np.testing.assert_array_equal(slow_ids(p, t), [0])

    def test_crossing_includes_threshold_and_handles_miss(self):
        xy = np.zeros((2, 4, 2))
        xy[0, :, 0] = [11., 12., 13., 11.]
        t = np.tile([0., .48, 1., 1.49], (2, 1))
        np.testing.assert_array_equal(first_crossing(xy, t), [1., np.inf])

    def test_teacher_labels_but_does_not_drive(self):
        pred = torch.zeros(2, 4, 6, 2)
        pred[:, 1, :, 0] = 4.
        prior = torch.zeros(2, 4)
        obs = torch.zeros(2, 4, 3)
        def model(x, p):
            return torch.distributions.Categorical(logits=p), None
        def fixed(*args):
            return pred[:, 1].numpy()
        first = SimpleNamespace(encode_candidates=lambda *args: (pred, prior, obs), model=model)
        other = SimpleNamespace(plan=fixed)
        collector = Collector(SimpleNamespace(members=[first, other, other]), model, SEEDS[0])
        for _ in range(12):
            plan = collector.plan("greedy", None, None, None)
            np.testing.assert_allclose(plan[:, :, 0], 1.)
        self.assertEqual(len(collector.examples), 6)
        targets = join(collector.examples)[3]
        torch.testing.assert_close(targets[:, :, 0], torch.full((12, 6), 4.))
        late = Collector(SimpleNamespace(members=[first, other, other]), model, SEEDS[0], late=True)
        for i in range(12):
            late.plan("greedy", None, None, None)
            self.assertEqual(len(late.examples), max(0, i - 6))
