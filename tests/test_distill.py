import unittest
import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from experiments.prepare_distill import logged_xy
from experiments.train_distill import blend, objective, low_speed_choice


class DistillTest(unittest.TestCase):
    def test_local_frame_at_nonzero_anchor(self):
        times = np.arange(61)[None, :] * .1
        poses = np.stack([times * 0 + 200., times + 9., times * 0 + np.pi / 2], 2)
        xy = logged_xy(times, poses, 30)
        np.testing.assert_allclose(xy[0, :, 0], np.arange(1, 7) * .5)
        np.testing.assert_allclose(xy[0, :, 1], 0, atol=1e-8)

    def test_blend_is_order_invariant(self):
        pred = torch.arange(96.).reshape(2, 4, 6, 2)
        weights = torch.tensor([[0., 0., 1., 0.], [.5, 0., 0., .5]])
        plan = blend(pred, weights)
        torch.testing.assert_close(plan[0], pred[0, 2])
        torch.testing.assert_close(plan[1], (pred[1, 0] + pred[1, 3]) / 2)
        torch.testing.assert_close(plan, blend(pred.flip(1), weights.flip(1)))

    def test_distillation_and_control_gradients(self):
        p = torch.zeros(1, 6, 2, requires_grad=True)
        teacher = torch.ones_like(p)
        truth = -teacher
        loss = objective(p, teacher, truth, .75)
        loss.backward()
        self.assertTrue((p.grad < 0).all())
        p.grad = None
        objective(p, None, truth, 0).backward()
        self.assertTrue((p.grad > 0).all())
        with self.assertRaises(ValueError):
            objective(p, teacher, truth, 1.1)


    def test_low_speed_boundary(self):
        pred = torch.zeros(2, 4, 6, 2)
        pred[:, 1, :, 0] = 2.
        prob = torch.tensor([[.75, .25, 0., 0.]]).repeat(2, 1)
        plan = low_speed_choice(pred, prob, torch.tensor([.49, .5]))
        torch.testing.assert_close(plan[0], pred[0, 0])
        torch.testing.assert_close(plan[1], blend(pred, prob)[1])
