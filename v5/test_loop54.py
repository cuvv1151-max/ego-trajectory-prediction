import unittest
import numpy as np
from v5.audit54 import opportunity
from v5.graph54 import example
from v5.retrieve54 import rank, eligible, SECTORS
from v5.report54 import evaluate, stats


class LoopTests(unittest.TestCase):
    def test_motion(self):
        t = np.arange(21.)
        self.assertIsNone(opportunity(t,np.zeros((21,2))))
        self.assertGreater(opportunity(t,np.column_stack([2*t,t*0]))[0],5)
        circle = 8*np.column_stack([np.cos(t*np.pi/10),np.sin(t*np.pi/10)])
        self.assertLess(opportunity(t,circle)[0],1e-9)
        self.assertIsNone(opportunity(t/4,circle))

    def test_shift(self):
        grid = np.zeros((20,SECTORS))
        grid[3,8] = 1
        spectra = np.fft.rfft([grid,np.roll(grid,7,axis=1)],axis=2)
        j,score,yaw = rank(spectra,0,np.array([1]))
        self.assertEqual(j,1)
        self.assertAlmostEqual(score,1.)
        self.assertAlmostEqual(yaw,7*2*np.pi/SECTORS)

    def test_wrong_place(self):
        rows = [dict(time=t,log=l,location=c) for t,l,c in
                [(1,'a','x'),(2,'a','x'),(3,'c','y'),(4,'b','x'),(4,'d','x')]]
        np.testing.assert_array_equal(eligible(rows,4),[0,1])
        world = np.tile(np.eye(4),(5,1,1))
        world[1,0,3] = 20
        matches = [dict(query=i,match=1,score=.8,accepted=True) for i in [3,4]]
        metrics = stats(evaluate(rows,matches,world),'accepted')
        self.assertEqual(metrics['fp'],2)
        self.assertEqual(metrics['missed'],2)

    def test_graph(self):
        truth, before, after = example()
        np.testing.assert_array_equal(before[0],after[0])
        self.assertLess(np.linalg.norm(after[-1,:2]),.1)
        self.assertLess(np.linalg.norm(after[:,:2]-truth[:,:2]),
                        np.linalg.norm(before[:,:2]-truth[:,:2]))
