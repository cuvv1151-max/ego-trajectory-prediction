import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional PyTorch tests")
from experiments.train_topk import make_model
from experiments.evaluate_temporal import paired
import numpy as np


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.x = torch.randn(4,21)
        self.a = torch.randn(4,5,5,5)
        self.a[...,4] = 1
        self.a[0,...,4] = 0
        self.a[1,1,2,4] = 0
        self.a[2,2,-1,4] = 0

    def test_masks_and_order(self):
        model = make_model("time_full")
        changed = self.a.clone()
        changed[0,...,:4] = 123
        changed[1,1,2,:4] = 123
        changed[2,2,:,:4] = 123
        y = model(self.x,self.a)
        torch.testing.assert_close(y,model(self.x,changed))
        torch.testing.assert_close(y,model(self.x,self.a.flip(1)),atol=1e-6,rtol=1e-5)
        self.assertFalse(torch.allclose(y,model(self.x,torch.zeros_like(self.a))))
        y.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_control(self):
        masked = make_model("time_masked")
        full = make_model("time_full")
        full.load_state_dict(masked.state_dict())
        torch.testing.assert_close(masked(self.x,self.a),full(self.x,torch.zeros_like(self.a)))

    def test_pairing(self):
        result = paired(np.array([-2.,-2.,1.]),np.array([0,0,1]))
        np.testing.assert_allclose(result,[-1,-2,1,1])
