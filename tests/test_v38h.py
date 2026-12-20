import unittest
import numpy as np

from v3_reports.v38h_maps import Maps, envelope
from v3_reports.v38h_replay import sample


class MapScoreTests(unittest.TestCase):
    def setUp(self):
        ring = np.array([[0.,0.],[20.,0.],[20.,20.],[0.,20.]])
        self.maps = Maps([ring])
        self.pose = np.array([[10.,10.,0.]])
        self.batch = np.zeros((1,16,6,2))

    def test_interior_and_exterior(self):
        self.batch[:,1,:,0] = 12
        costs = self.maps.costs(self.batch,self.pose)
        self.assertEqual(len(costs),5)
        for score in costs.values():
            self.assertEqual(score[0,0],0)
            self.assertGreaterEqual(score[0,1],4)

    def test_margin_and_vehicle(self):
        self.batch[:,1,:,0] = 9.8
        self.batch[:,2,:,0] = 7
        costs = self.maps.costs(self.batch,self.pose)
        self.assertEqual(costs["MAP2"][0,1],0)
        self.assertGreater(costs["MAP3"][0,1],0)
        self.assertEqual(costs["MAP3"][0,2],0)
        self.assertGreater(costs["MAP4"][0,2],0)

    def test_hole_covered_by_second_polygon(self):
        ring = self.maps.rings[0]
        hole = ring*.2+8
        for rings,expected in (([(ring,hole)],4), ([(ring,hole),hole],0)):
            c = Maps(rings).costs(self.batch,self.pose)
            self.assertEqual(c["MAP2"][0,0],expected)

    def test_stationary_heading(self):
        pose = np.array([[0.,0.,np.pi/2]])
        corners = np.array(list(envelope(self.batch,pose)))
        self.assertAlmostEqual(corners[...,1].max(),4.1)
        self.assertAlmostEqual(corners[...,0].max(),1.2)

    def test_excludes_whole_drives(self):
        parents = np.repeat(np.arange(5),4)
        ids = sample(parents,{3:17,6:37})
        np.testing.assert_array_equal(parents[ids],[2,3,4])
        np.testing.assert_array_equal(ids,sample(parents,{3:17,6:37}))
        self.assertEqual(len(sample(parents,{})),5)


class ReportTests(unittest.TestCase):
    def test_reject_partial_or_duplicate(self):
        from v3_reports.v38h_report import matrix, ARMS
        rows = [dict(clip=0,seed=17,cohort="hold",arm=a) for a in ARMS]
        for bad in (rows[:-1], rows + rows[:1], rows[:-1]+[dict(rows[-1],cohort="start")]):
            with self.assertRaises(ValueError):
                matrix(bad,1)

    def test_distinguish_swaps_from_no_change(self):
        from v3_reports.v38h_report import matrix, summarize, ARMS
        rows = [dict(clip=i,seed=17,cohort=("hold","start")[i],arm=a,mean_error=1,
                     final_error=2,overlap=0,off_map=int(i==(a=="MAP0")),reaches_2m=1-i)
                for i in range(2) for a in ARMS]
        report = list(summarize("city","dev",matrix(rows,2)))
        self.assertEqual(report[1][9:12],[1,1,1])
        self.assertEqual(report[1][-4:],[1,1,1,1])
