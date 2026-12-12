import unittest
import numpy as np
try:
    import torch
    import scipy
    import matplotlib
except ImportError:
    raise unittest.SkipTest("Optional map tests")
from src.features.hdmap import project, utm17, reachable, match
from experiments.prepare_hdmap import filter_lead
from experiments.train_hdmap import clear_lead, expand, make_model


class MapTests(unittest.TestCase):
    def test_projection(self):
        np.testing.assert_allclose(utm17(np.array([[-81.,0.]])),[[500000,0]])
        line = np.array([[0.,0.],[0.,0.],[10.,0.]])
        d,l,h,k,left = project(line,np.array([[3.,-1.],[6.,2.]]))
        np.testing.assert_allclose([d,l,h,k,left],[[1,2],[-1,2],[0,0],[0,0],[7,4]])
        t = np.linspace(0,np.pi/2,121)
        arc = 20*np.column_stack((np.cos(t),np.sin(t)))
        self.assertAlmostEqual(project(arc,arc[60:61])[3][0],.05,places=3)

    def test_links_and_abstention(self):
        lines = {1:np.array([[0.,0.],[10.,0.]]),2:np.array([[10.,0.],[20.,0.]])}
        areas = {i:np.array([[x,-1],[x+10,-1],[x+10,1],[x,1],[x,-1]])
                 for i,x in [(1,0),(2,10)]}
        poses = np.array([[3.,0.,0.],[3.,0.,0.],[3.,0.,np.pi]])
        road,feat,count,_ = match(poses[:,:2],poses[:,2],lines,areas,[])
        np.testing.assert_array_equal(road,[1,1,0])
        feat[1,5] = 1
        x = np.zeros((3,21))
        x[:,12:14] = [1,10]
        for linked,expected in [(True,0),(False,1)]:
            graph = {1:[2] if linked else [],2:[]}
            edges = reachable(graph,lines)
            self.assertNotIn((2,1),edges)
            state = filter_lead(x,poses,road,feat,count,areas,[],edges)
            np.testing.assert_array_equal(state,[expected,-1,-1])

    def test_initial_equivalence_and_mask(self):
        model = make_model("time_full")
        head = expand({"state":model.state_dict()})
        x = torch.randn(2,21)
        a = torch.zeros(2,5,5,5)
        torch.testing.assert_close(model(x,a),head(torch.cat([x,torch.randn(2,7)],1),a))
        cleared = clear_lead(x,np.array([True,False]))
        torch.testing.assert_close(cleared[1],x[1])
        torch.testing.assert_close(cleared[:,:12],x[:,:12])
        torch.testing.assert_close(cleared[:,17:19],x[:,17:19])
        self.assertEqual(cleared[0,12:17].abs().sum()+cleared[0,19:].abs().sum(),0)
