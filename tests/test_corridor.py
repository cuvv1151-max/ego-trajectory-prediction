import unittest
import numpy as np
from src.features.corridor import corridor, compatible, fill


class CorridorTest(unittest.TestCase):
    def test_branch_and_loop(self):
        graph = {1:[2],2:[3,4],3:[],4:[]}
        lengths = {i:20 for i in graph}
        self.assertEqual(corridor(1,4,graph,lengths),{1:-16,2:4})
        self.assertEqual(corridor(1,4,graph,lengths,3),{1:-16})
        graph[2]=[1]
        self.assertEqual(corridor(1,4,graph,lengths),{1:-16,2:4})
        self.assertFalse(compatible(0,1,graph))
        self.assertFalse(compatible(1,3,graph))

    def fixture(self):
        x = np.zeros((1,21))
        x[0,6],x[0,11] = -1,.5
        times = np.arange(-2,.1,.5)[None,:]
        hist = np.zeros((1,5,3))
        hist[0,:,0] = times[0]*2
        boxes = np.array([[1.,8+i,2.5,0,4,2] for i in range(5)])
        line = np.array([[-10.,0.],[20.,0.]])
        ring = np.array([[-10.,-3.],[20.,-3.],[20.,3.],[-10.,3.],[-10.,-3.]])
        return x,hist,times,boxes,np.arange(6),range(5),({1:line},{1:ring},[],{1:[]})

    def test_history_reconstruction(self):
        args = self.fixture()
        info = fill(*args)
        self.assertEqual(info[0,0],1)
        self.assertAlmostEqual(info[0,1],12)
        np.testing.assert_allclose(args[0][0,12:17],[1,12,2.5,1,0])
        np.testing.assert_allclose(args[0][0,19:21],[1,2])

    def test_rejections_leave_input_unchanged(self):
        for case in ("existing","opposing","missing","ego","past"):
            args = self.fixture()
            x,hist,_,boxes = args[:4]
            if case=="existing":
                x[0,12] = 1
            if case=="opposing":
                boxes[:,3] = np.pi
            if case=="missing":
                boxes[2,0] = 2
            if case=="ego":
                x[0,6] = 0
            if case=="past":
                hist[0,-2,2] = np.pi
            old = x.copy()
            self.assertEqual(fill(*args)[0,0],0)
            np.testing.assert_array_equal(old,x)

