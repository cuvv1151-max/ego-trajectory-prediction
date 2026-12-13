import unittest
import torch
from experiments.cross_attention import Cross, blend


class CrossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.p = torch.randn(3,4,6,2)
        self.z = torch.randn(3,4)
        self.x = torch.randn(3,5,14)
        self.x[:,:,0] = torch.tensor([[0]*5,[1,0,0,0,0],[1,1,1,0,0]])
        self.net = Cross()
        nn = self.net.out
        torch.nn.init.ones_(nn.weight)

    def test_recover_student(self):
        target = blend(self.p,self.z.softmax(1))
        torch.testing.assert_close(Cross()(self.p,self.z,self.x),target)
        torch.testing.assert_close(self.net(self.p,self.z,self.x)[0],target[0])

    def test_permutation_and_padding(self):
        out = self.net(self.p,self.z,self.x)
        self.x[self.x[:,:,0]==0] = 0
        torch.testing.assert_close(out,self.net(self.p,self.z,self.x.flip(1)))

    def test_mass_and_single(self):
        w = self.net.weights(self.p,self.x)
        torch.testing.assert_close(w.sum(1),torch.tensor([[0.]*4,[1.]*4,[1.]*4]))
        torch.testing.assert_close(w[1],Cross(True).weights(self.p,self.x)[1])

    def test_condition_and_gradients(self):
        w = self.net.weights(self.p,self.x)
        self.assertFalse(torch.allclose(w[2],self.net.weights(self.p+5,self.x)[2]))
        w[:,0].sum().backward()
        for layer in (self.net.query,self.net.key):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(),0)

