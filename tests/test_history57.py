import unittest
import numpy as np
import torch
from experiments.history57 import Expert, integrate, onset, replace


class StartExpertTests(unittest.TestCase):
    def test_onset_boundary_and_censoring(self):
        x = torch.tensor([[.25,.5,.5,.5,.5,.5], [0.,0.,0.,0.,0.,.25],
                          [0.,.1,.2,.3,.4,.5], [-1.,-2.,-3.,-4.,-5.,-6.]])
        self.assertEqual(onset(x).tolist(), [0,5,6,6])

    def test_constant_acceleration(self):
        t = torch.arange(1,7)*.5
        pred = integrate(torch.tensor([.3]), torch.ones(1,6))
        torch.testing.assert_close(pred[0], .3*t+.5*t*t)

    def test_lateral_and_inactive_preserved(self):
        old = np.arange(36, dtype=float).reshape(3,6,2)
        new = replace(old, np.array([True,False,True]), np.zeros((3,6)))
        np.testing.assert_array_equal(old[:,:,1], new[:,:,1])
        np.testing.assert_array_equal(old[1], new[1])
        self.assertFalse(new[[0,2],:,0].any())
        self.assertEqual(old[2,0,0], 24)

    def test_monotone_and_gradients(self):
        net = Expert()
        x = torch.rand(4,14)
        path, p, z = net(x)
        self.assertTrue((path.diff(dim=1) >= 0).all())
        self.assertEqual(z.shape, (4,7))
        (path.sum()+p.sum()+z.sum()).backward()
        self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))
