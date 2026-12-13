import unittest
import numpy as np
import torch
from experiments.bottleneck import mask, metrics, labels


class BottleneckTest(unittest.TestCase):
    def test_mask_preserves_ego(self):
        x,a = np.ones((2,21)),np.ones((2,5,5,5))
        for mode in ("no_lead","no_tracks","no_traffic"):
            y,b = mask(x,a,mode)
            self.assertTrue(y[:,:12].all() and y[:,17:19].all())
            self.assertEqual(bool(y[:,12:17].any()),mode=="no_tracks")
            self.assertEqual(bool(y[:,19:].any()),mode=="no_tracks")
            self.assertEqual(bool(b.any()),mode=="no_lead")
        self.assertTrue(x.all() and a.all())

    def test_blend_can_outperform_discrete_oracle(self):
        p = torch.tensor([[[[-1.,0.]],[[1.,0.]]]])
        v = metrics(p,torch.zeros(1,2),torch.zeros(1,1,2))
        self.assertEqual(v["gap"].item(),-1.)
        self.assertEqual(v["regret"].item(),0.)

    def test_oracles_independent(self):
        p = torch.tensor([[[[0.,0.],[3.,0.]],[[5.,0.],[0.,0.]]]])
        v = metrics(p,torch.tensor([[0.,1.]]),torch.zeros(1,2,2))
        self.assertEqual(v["regret"].item(),1.)
        self.assertEqual(v["minfde"].item(),0.)

    def test_exclusive(self):
        p = np.zeros((2,65,3))
        p[0,34,2] = 1
        c = dict(audit=np.zeros((2,7),int),slowing=np.array([True,False]),
                 start=np.zeros(2,bool),hold=np.zeros(2,bool))
        g = labels(dict(poses=p,times=np.tile(np.arange(65),(2,1))),c)
        np.testing.assert_array_equal(sum(v for k,v in g.items() if k.startswith("exclusive_")),np.ones(2))
        self.assertTrue(g["exclusive_turn"][0])

