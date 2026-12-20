import unittest
import numpy as np

from v3_reports.v38g_cases import cases, policy, depth, attribution


class CaseTests(unittest.TestCase):
    def test_added_only(self):
        np.testing.assert_array_equal(cases(np.array([0,1,0,1]),np.array([1,0,0,1])),[0])
        with self.assertRaises(ValueError):
            cases(np.array([0]),np.array([2]))

    def test_only_one_step(self):
        for arm, expected in (("only_ca",["cv","ca","cv"]),("skip_ca",["ca","cv","ca"])):
            self.assertEqual([policy(arm,k,1) for k in range(3)],expected)

    def test_outside_distance_with_hole(self):
        ring = np.array([[0.,0.],[8.,0.],[8.,8.],[0.,8.]])
        hole = ring/4 + 2
        self.assertAlmostEqual(depth(np.array([[3.,3.]]), [(ring,hole)]),1)
        self.assertAlmostEqual(depth(np.array([[11.,12.]]), [ring]),5)
        self.assertEqual(depth([], [ring]),0.)

    def test_unknown_log_not_negative(self):
        d = dict(times=np.arange(5)[None,:]*.1,offsets=np.zeros(6,int),boxes=np.empty((0,6)))
        cv = np.tile([50.,0,0,4,2],(1,6,1))
        ca = cv.copy()
        ca[0,-1,0] = 1
        event = (0,[8],np.zeros(3),np.zeros((2,6,2)),dict(cv=cv,ca=ca),[1.])
        row, = attribution(d,event,5,17)
        self.assertEqual(row[4:9],[3.,0,0,1,1])
        self.assertEqual(row[-4:],[""]*4)
