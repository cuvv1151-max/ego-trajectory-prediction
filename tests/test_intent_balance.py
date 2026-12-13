import unittest
import numpy as np
import torch
from experiments.intent_balance import cutoff, Head, fit
from experiments.intent_balance_report import ap


class BalanceTest(unittest.TestCase):
    def test_cutoff_ties(self):
        p = np.array([.9,.8,.8,.3,.1])
        y = np.array([1,1,0,0,0],bool)
        self.assertEqual(cutoff(p,y),.9)
        self.assertEqual(cutoff(p,y,.34),.8)

    def test_ap(self):
        y = np.array([True,False,True,False])
        self.assertEqual(ap(y,np.ones(4)),.5)
        self.assertAlmostEqual(ap(y,np.array([4.,3.,2.,1.])),(1+2/3)/2)

    def test_hierarchy(self):
        torch.set_num_threads(2)
        x = torch.zeros(12,143)
        y = torch.arange(6).repeat(2)
        v = (y>=2).float()*.5
        net = Head((x,v,y),17,"hierarchy")
        q = net(x,v)
        self.assertTrue((q[v<.5,2:]==0).all())
        self.assertTrue((q[v>=.5,:2]==0).all())
        net.shift.fill_(1.)
        r = net(x,v)
        torch.testing.assert_close(r[v>=.5],q[v>=.5])
        self.assertTrue((r[v<.5,1]>q[v<.5,1]).all())
        torch.testing.assert_close(r.sum(1),torch.ones(12))

    def test_flat(self):
        torch.set_num_threads(2)
        x = torch.zeros(18,11)
        y = torch.arange(6).repeat(3)
        for m in ("ce","weighted","sample","focal"):
            self.assertTrue(torch.isfinite(fit(x,y,17,m,6)(x)).all())

