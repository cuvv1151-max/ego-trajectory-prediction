import unittest
import numpy as np
from v3_reports.v38_actor60 import interpolate
from v3_reports.v38_trace60 import local, rule, record_actors


class TraceTests(unittest.TestCase):
    def test_intervention(self):
        self.assertEqual([rule("first_D3", t) for t in (0,5,55)], ["D3","M2","M2"])
        self.assertEqual([rule("first_M2", t) for t in (0,5,55)], ["M2","D3","D3"])

    def test_coordinates(self):
        np.testing.assert_allclose(local(np.array([[2.,5.]]), [2.,3.,np.pi/2]), [[2.,0.]], atol=1e-8)

    def test_missing_tracks_and_heading_wrap(self):
        d = dict(times=np.array([[0.,.1]]), offsets=np.arange(3),
                 boxes=np.array([[3,1,0,3.1,4,2],[3,3,0,-3.1,4,2]],float))
        self.assertIsNone(interpolate(d,5,.05))
        self.assertIsNone(interpolate(d,3,.2))
        self.assertAlmostEqual(interpolate(d,3,.05)[0],2.)
        self.assertAlmostEqual(interpolate(d,3,.05)[2],np.pi)
        d["times"][0,1] = .4
        self.assertIsNone(interpolate(d,3,.05))
