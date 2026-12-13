import struct
import unittest
import numpy as np
from scipy.spatial import cKDTree
from src.features.hdmap import utm_north, utm17, decode, inside, project
from experiments.prepare_boston import select, indices


class BostonTest(unittest.TestCase):
    def test_exclude_parent(self):
        names = ["a_100_200.db", "a_301_400.db", "b_100_200.db", "c_1_2.db"]
        actual = select(names, {"a"}, 2)
        self.assertEqual(set(actual), {"b","c"})
        self.assertEqual(actual, select(names[::-1], {"a"}, 2))
        with self.assertRaises(ValueError):
            select(names, {"a"}, 3)

    def test_causal_sampling(self):
        times = np.arange(0, 9000000, 50000)
        ids = indices(times)
        np.testing.assert_array_equal(times[ids[:5]], np.arange(5)*500000)
        ticks = times[ids[4]] + np.arange(61)*100000
        self.assertTrue(np.all(times[ids[4:]] <= ticks))
        self.assertIsNone(indices(times[:120]))

    def test_meridians(self):
        a = utm_north(np.array([[-69., 0.]]), 19)
        np.testing.assert_allclose(a, [[500000., 0.]])
        np.testing.assert_allclose(a, utm17(np.array([[-81., 0.]])))

    def test_hole(self):
        blob = b"GP"+bytes([0,3])+struct.pack("<I",4326)+bytes(32)+struct.pack("<BII",1,3,2)
        for width in (.002,.001):
            pts = np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*width + [-71.,42.]
            blob += struct.pack("<I",5)+pts.astype("<f8").tobytes()
        rings = decode(blob, True, 19)
        xy = utm_north(np.array([[-71.,42.],[-71.0015,42.],[-71.003,42.]]),19)
        np.testing.assert_array_equal(inside(cKDTree(xy),rings),[1])
        self.assertLess(project(rings,xy)[0][0], project(rings[0],xy)[0][0])
