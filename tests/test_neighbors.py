import unittest
import numpy as np
import torch
from experiments.neighbor_attention import Interaction, read
from src.features.neighbors import tokens


class NeighborTest(unittest.TestCase):
    def test_no_test_access(self):
        with self.assertRaises(ValueError):
            read(["test0"])

    def test_empty_and_padding(self):
        p = torch.randn(2,4,6,2)
        z = torch.randn(2,4)
        x = torch.zeros(2,5,14)
        net = Interaction("attention")
        net.value.weight.data.fill_(1)
        net.key.weight.data.fill_(2)
        x[:,:,1:] = 3
        torch.testing.assert_close(net(p,z,x),Interaction("student")(p,z,x))
        x[:,0,0] = 1
        torch.testing.assert_close(net.weights(x),x[:,:,0])

    def test_permutation_and_single(self):
        x = torch.zeros(1,5,14)
        x[0,:2,0] = 1
        x[0,1,5] = 1
        net = Interaction("attention")
        torch.testing.assert_close(net.weights(x),Interaction("mean").weights(x))
        net.key.weight.data[0,5] = 1
        self.assertGreater(net.weights(x)[0,1].item(),.5)
        torch.testing.assert_close(net.weights(x.flip(1)),net.weights(x).flip(1))
        self.assertEqual(Interaction("single").weights(x).tolist(),[[1,0,0,0,0]])

    def test_map_priority_and_history(self):
        times = np.arange(-2,.1,.5)[None,:]
        h = np.zeros((1,5,3))
        h[0,:,0] = 2*times[0]
        x = np.zeros((1,21))
        x[0,[6,11,12]] = [-1,.5,1]
        lines = {1:np.array([[-10.,0.],[20.,0.]])}
        areas = {1:np.array([[-10.,-3.],[20.,-3.],[20.,3.],[-10.,3.],[-10.,-3.]])}
        boxes = np.array([[j,5.+j*3,0.,np.pi if j==0 else 0.,4.,2.]
                          for i in range(6) for j in range(3)])
        args = x,h,times,boxes,np.arange(0,19,3),range(5),(lines,areas,[],{1:[]})
        ctx,a = tokens(*args)
        self.assertEqual(a[0].tolist(),[1,1,1,0,1,1,2])
        self.assertAlmostEqual(ctx[0,0,4],.2)
        boxes[15:] = 999
        np.testing.assert_array_equal(ctx,tokens(*args)[0])
        boxes[7,0] = 99
        self.assertEqual(tokens(*args)[1][0,-1],1)
