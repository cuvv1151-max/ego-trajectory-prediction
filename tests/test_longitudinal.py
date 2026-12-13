import unittest
import torch
import numpy as np
from experiments.longitudinal import classify, select, inputs, plan, blend, data
from experiments.longitudinal_report import confusion, rates


class MotionTests(unittest.TestCase):
    def test_six(self):
        v = torch.tensor([0.,0.,2.,2.,4.,4.])
        end = torch.tensor([.3,2.,4.,2.,2.,0.])
        xy = torch.zeros(6,6,2)
        xy[:,:,0] = end[:,None]*torch.arange(1,7)*.5
        torch.testing.assert_close(classify(v,xy),torch.arange(6))

    def test_mode_isolation(self):
        raw = np.ones((2,21))
        agents = np.ones((2,5,5,5))
        x,_ = inputs(raw,agents)
        raw[:,12:17] = 0
        raw[:,19:] = 0
        y,_ = inputs(raw,agents*0)
        torch.testing.assert_close(select(x,"ego"),select(y,"ego"))
        self.assertFalse(select(x,"lead")[:,18:].any())
        self.assertTrue(select(x,"multi")[:,18:].all())

    def test_same_class_preserves_blend(self):
        p = torch.rand(3,4,6,2)
        z = torch.rand(3,4)
        torch.testing.assert_close(plan(p,z,torch.zeros(3),torch.rand(3,6)),blend(p,z.softmax(1)))

    def test_confusion(self):
        cm = confusion(np.array([0,0,1]),np.array([0,1,1]))
        np.testing.assert_allclose(rates(cm)[0],[1,.5,2/3])
        np.testing.assert_allclose(rates(cm)[1],[.5,1,2/3])
        self.assertTrue(np.isfinite(rates(cm)).all())

    def test_reject_test(self):
        with self.assertRaises(ValueError):
            data(["test0"])

