import unittest

import numpy as np

from v3_reports.v38_motion import align, compare, interval


class MotionTests(unittest.TestCase):
    def test_time_wrap_gap_and_identity(self):
        times = np.array([0., .4, .6, 1., 3.])
        rows = np.array([[4,2,0,3.1,4,2], [4,4,0,-3.1,4,2],
                         [4,8,0,0,4,2], [7,1,0,0,4,2]])
        out = align(times, np.array([1,2,3,4]), rows, np.array([5,4]))
        self.assertTrue(np.isnan(out[0]).all())
        self.assertAlmostEqual(out[1,0,2], np.pi)
        self.assertAlmostEqual(out[1,0,0], 3)
        self.assertEqual(out[1,1,0], 8)
        self.assertTrue(np.isnan(out[1,2:]).all())

    def test_wide_bracket_and_duplicate(self):
        times = np.array([0.,1.,3.])
        rows = np.ones((2,6))
        out = align(times, np.array([0,1]), rows, np.array([1]))
        self.assertTrue(np.isnan(out[0,0]).all())
        with self.assertRaises(ValueError):
            align(times, np.array([1,1]), rows, np.array([1]))

    def test_unknown_preserved_and_actor_swap(self):
        cv = np.tile([0.,0.,0.,4.,2.], (2,6,1))
        cv[1,:,0] = 50
        log = cv[::-1].copy()
        log[0,0] = np.nan
        risk, count = compare(np.zeros((1,3)), np.zeros((1,16,6,2)),
                              np.array([0,0]), cv, log)
        self.assertTrue(risk.all())
        np.testing.assert_array_equal(count[:,0,0], [0,0,16,16])
        np.testing.assert_array_equal(count[:,0,1], [0,16,16,0])

    def test_ratio_and_empty_denominator(self):
        w = np.array([[2,0],[1,1],[0,2]])
        self.assertEqual(interval(np.zeros(2), np.zeros(2), w), [""]*3)
        self.assertEqual(interval(np.array([1,0]),np.array([2,0]),w), [.5]*3)
