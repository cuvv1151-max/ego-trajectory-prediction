import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest('Optional PyTorch tests')
from experiments.train_topk import Forecast


class TopK(unittest.TestCase):
    def test_empty_and_partial(self):
        x = torch.randn(4, 21)
        a = torch.zeros(4, 5, 5, 5)
        a[1:, 0, :, :] = 1
        for mode in ["mean3", "mean5", "attention5"]:
            m = Forecast(mode)
            y = m(x, a)
            self.assertTrue(torch.isfinite(y).all())
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
            b = a.clone()
            b[:, 1:, :, :4] = 7
            torch.testing.assert_close(y, m(x, b))

    def test_permutation(self):
        a = torch.randn(4, 5, 5, 5)
        a[:, :, :, 4] = 1
        x = torch.randn(4, 21)
        for mode in ["mean5", "attention5"]:
            m = Forecast(mode)
            torch.testing.assert_close(m(x, a), m(x, a.flip(1)), rtol=1e-5, atol=1e-6)
