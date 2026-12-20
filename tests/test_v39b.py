import unittest
import torch
from v39.geometry import relations


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.b = dict(agents=torch.tensor([[[[1.,2.,1.,0.,4.,2.,1.]]]]),
                      agent_mask=torch.tensor([[True]]),
                      lanes=torch.tensor([[[[1.,2.,-1.,0.],[0.,0.,1.,0.]],
                                           [[1.,1.,.6,.8],[10.,0.,1.,0.]]]]),
                      lane_mask=torch.tensor([[True,True]]))

    def test_local_and_multi(self):
        out = relations(self.b)
        self.assertEqual(out.valid.tolist(),[[[True,True]]])
        torch.testing.assert_close(out.features[0,0],torch.tensor([[1.,2.,1.,0.],[.8,.6,.6,-.8]]))

    def test_empty_and_mask(self):
        self.b["lanes"].fill_(float("nan"))
        self.b["lane_mask"].fill_(False)
        out = relations(self.b)
        self.assertFalse(out.matched.any())
        self.assertTrue((out.features==0).all())
        self.b["lanes"] = self.b["lanes"][:,:0]
        self.b["lane_mask"] = self.b["lane_mask"][:,:0]
        self.assertFalse(relations(self.b).matched.any())

    def test_absent(self):
        self.b["agents"][...,6] = 0
        self.assertFalse(relations(self.b).valid.any())
        self.b["agents"][...,6] = 1
        self.b["agent_mask"].fill_(False)
        self.assertFalse(relations(self.b).valid.any())

    def test_boundary_and_tie(self):
        self.b["lanes"][0,0] = torch.tensor([[5.,2.,.5,.8660254],[-3.,2.,1.,0.]])
        self.b["lanes"][0,1] = torch.tensor([[5.01,2.,1.,0.],[1.,2.,0.,1.]])
        out = relations(self.b)
        self.assertEqual(out.valid.tolist(),[[[True,False]]])
        self.assertAlmostEqual(out.features[0,0,0,0].item(),-2.)

    def test_reflection(self):
        a = relations(self.b)
        self.b["agents"][...,[1,3]] *= -1
        self.b["lanes"][...,[1,3]] *= -1
        b = relations(self.b)
        torch.testing.assert_close(a.features*torch.tensor([1,-1,1,-1]), b.features)
        torch.testing.assert_close(a.valid,b.valid)
