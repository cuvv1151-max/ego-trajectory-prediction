import unittest
import torch
import numpy as np
from src.features.route_bank import curve, paths, route, proposals, lengths_of
from experiments.route_bank import bank


class RouteTests(unittest.TestCase):
    def test_paths(self):
        graph = {1:[2,3],2:[1],3:[4],4:[]}
        length = dict.fromkeys(graph,10)
        self.assertEqual(paths(1,2,graph,length,15),[(1,3,4)])
        self.assertEqual(paths(1,2,graph,length,30),[])

    def test_curve(self):
        s = np.arange(6.)
        np.testing.assert_allclose(curve(s,0)[:,0],s)
        np.testing.assert_allclose(curve(s,.1)[:,1],-curve(s,-.1)[:,1])

    def test_offset(self):
        line = np.array([[0.,0.],[50.,0.]])
        xy = route(line,40,50,np.array([10.,1.,0.]),np.array([0.,6.,12.]))
        np.testing.assert_allclose(xy,[[0,0],[6,-.5],[12,-1]])

    def test_no_lane_or_stopped(self):
        lines = {1:np.array([[0.,0.],[40.,0.]])}
        areas = {1:np.array([[0.,-2.],[40.,-2.],[40.,2.],[0.,2.],[0.,-2.]])}
        p = np.zeros((3,4,6,2))
        p[1:,:,:,0] = np.arange(1,7)
        a,m,n = proposals(np.array([[2.,0.,0.],[2.,10.,0.],[2.,0.,0.]]),p,np.zeros((3,4)),
                          (lines,areas,[],{1:[]}),lengths_of(lines))
        np.testing.assert_array_equal(n,[0,0,1])
        np.testing.assert_allclose(a[:2],m[:2])
        np.testing.assert_allclose(m[2],p[2])

    def test_budget_and_retention(self):
        p = torch.arange(48,dtype=torch.float).reshape(1,4,6,2)
        z = torch.tensor([[0.,1.,3.,2.]])
        for n in (2,4):
            a,b = bank(p,z,p,n)
            self.assertEqual(a.size(1),2*n)
            self.assertTrue(torch.isfinite(b).all())
            torch.testing.assert_close(a[:,:n],p[:,[2,3,1,0][:n]])

