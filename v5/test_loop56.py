import unittest
import numpy as np
from v5.prepare56 import segments
from v5.odom56 import grid, seed
from v5.graph56 import solve, rigid_fit


class TraversalTests(unittest.TestCase):
    def test_split(self):
        tracks = {i:[[t,0,0,log+'__scan']] for i,(t,log) in
                  enumerate([(0,'a'),(650000,'a'),(1300001,'a'),(1300002,'b')])}
        self.assertEqual(list(segments(tracks)),[[0,1],[2],[3]])

    def test_translation(self):
        p = np.random.default_rng(56).uniform(-10,10,(200,3))
        p[:,2] = 1
        T = seed(grid(p),p-[2,-.8,0],np.eye(4))
        np.testing.assert_allclose(T[:3,3],[2,-.8,0])

    def test_graph_direction(self):
        p = np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
        a = np.array([[4.,5.,np.pi/2],[4.,7.,np.pi/2]])
        before,after = solve(p,[0,2],a)
        np.testing.assert_allclose(after[[0,2]],a,atol=1e-7)
        np.testing.assert_allclose(rigid_fit(before,[0,2],a),after,atol=1e-7)
        with self.assertRaises(ValueError):
            solve(p,[0,0],a)
