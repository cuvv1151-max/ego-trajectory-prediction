import unittest
import numpy as np
import torch
from experiments.history5 import History5, history, mask, fetch, context, lengths_of


class HistoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.raw = np.zeros((3,21))
        self.raw[:,8:12] = [.4,.5,.55,.5]
        self.raw[:,0:8:2] = [-3.9,-3.1,-2.1,-1]
        self.seq,self.cv = history(self.raw)

    def test_velocity(self):
        torch.testing.assert_close(self.seq[:,:,2],torch.full((3,4),.2))
        torch.testing.assert_close(self.cv[0,:,0],torch.arange(1,7).float())
        other = self.raw.copy()
        other[:,12:] = 42
        torch.testing.assert_close(history(other)[0],self.seq)

    def test_matched_inputs(self):
        x = torch.ones(4,28)
        for m in ("mlp","gru","transformer","multi_task"):
            self.assertEqual(mask(x,m).sum(),0)
        self.assertEqual(mask(x,"lane").sum(),48)
        self.assertEqual(mask(x,"fusion").sum(),112)

    def test_shape_and_initialization(self):
        for mode in ("mlp","gru","transformer"):
            net = History5(mode)
            pred,z = net(self.seq,self.cv,torch.randn(3,28))
            torch.testing.assert_close(pred,self.cv)
            self.assertEqual(z.shape,(3,6))
            (pred.sum()+z.sum()).backward()
            self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))

    def test_lane_and_missing_tracks(self):
        lines = {1:np.array([[-5.,0.],[40.,0.]])}
        areas = {1:np.array([[-5.,-2.],[40.,-2.],[40.,2.],[-5.,2.],[-5.,-2.]])}
        actors = np.zeros((3,5,5,5))
        actors[:,:,-1,:2] = .5
        actors[:,:,-1,4] = 1
        pose = np.array([[0.,1.,0.],[0.,10.,0.],[0.,0.,0.]])
        a = context(self.raw,actors,pose,self.cv,(lines,areas,[],{1:[]}),lengths_of(lines))
        self.assertLess(a[0,11],0)
        self.assertEqual(a[1,:12].abs().sum(),0)
        self.assertEqual(a[:,12:].reshape(3,4,4)[:,:,2:].abs().sum(),0)

    def test_reject_unseen(self):
        with self.assertRaises(ValueError):
            fetch(["test0"])

