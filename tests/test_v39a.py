import unittest
import numpy as np
from v3_reports.v39a_inputs import links


class LaneLinks(unittest.TestCase):
    def test_same_key_and_direction(self):
        vehicles = np.array([[0.,0.,1.,0.]]*5)
        lines = np.zeros((5,3,10,4))
        lines[...,2] = 1
        lines[2,...,2] = -1
        lines[3,...,0] = 4.01
        lines[4,...,0] = 4
        ids = np.array([[0,1,-1],[0,2,-1],[0,1,2],[0,1,2],[2,-1,-1]])
        near, ok, many = links(vehicles,lines,ids,np.array([7,7,-7]))
        np.testing.assert_array_equal(near,[1,1,1,0,1])
        np.testing.assert_array_equal(ok,[1,1,0,0,1])
        np.testing.assert_array_equal(many,[0,1,0,0,0])

    def test_same_point_and_padding(self):
        lines = np.array([[[[0,0,-1,0],[5,0,1,0]],[[0,0,1,0],[0,0,1,0]]]])
        result = links(np.array([[0,0,1,0]]),lines,np.array([[0,-1]]),np.array([1]))
        np.testing.assert_array_equal(result,[[1],[0],[0]])

    def test_empty(self):
        out = links(np.zeros((0,4)),np.zeros((0,3,10,4)),np.empty((0,3),int),np.array([1]))
        self.assertEqual(np.asarray(out).shape,(3,0))


class CacheAudit(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.table = SimpleNamespace(sha256="abc", key=np.array([1]),
                                     points=np.zeros((1,10,2)), heading=np.zeros((1,10)))
        self.z = dict(segments_sha256="abc", segments=np.full((7,176),-1),
                      lane_flags=np.zeros((7,176,4),np.uint8), pose=np.zeros((7,3)),
                      agents=np.zeros((7,48,5,7)), agent_mask=np.zeros((7,48),bool),
                      times=np.tile(np.arange(-4,1),(7,1)), clip=np.zeros(7,int),
                      tick=np.arange(0,31,5), T=["clip"])
        self.z["agents"][:2,0,-1,[2,6]] = 1
        self.z["agent_mask"][:2,0] = True
        self.z["segments"][0,0] = 0

    def test_no_future_label_needed(self):
        from v3_reports.v39a_inputs import audit
        a = audit(self.z,self.table)
        self.assertEqual([a[k] for k in ("agents","full_history","no_map","no_agents","aligned","multi")],
                         [2,0,6,5,1,0])

    def test_invalid_inputs(self):
        from v3_reports.v39a_inputs import audit
        for name, index, value, error in [
            ("segments",(1,0),1,"segment indices"),
            ("times",(0,4),1,"history"),
            ("lane_flags",(1,0,3),1,"flags"),
            ("agent_mask",(0,0),False,"mask"),
            ("tick",0,5,"row order")]:
            z = dict(self.z)
            z[name] = z[name].copy()
            z[name][index] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,error):
                audit(z,self.table)
