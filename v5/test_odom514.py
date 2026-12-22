"""Unit tests for V5.14 (synthetic scans only, no data files)."""
import unittest
import numpy as np
from v5 import eval514 as ev, odom514 as od
from v5.odometry import voxel
from v5.test_odom513 import drive, view


def shift(x):
    T = np.eye(4)
    T[0, 3] = x
    return T


class Overlap(unittest.TestCase):
    def test_true_motion_scores_highest(self):
        tree, src = od.elevated(view(0)), voxel(view(4), .5)
        s = [od.overlap(tree, src, shift(x)) for x in (0, 2, 4, 6)]
        self.assertEqual(int(np.argmax(s)), 2)
        self.assertGreater(s[2], .8)

    def test_margin_keeps_the_default(self):
        tree, src = od.elevated(view(0)), voxel(view(4), .5)
        c = [('a', shift(0)), ('b', shift(4))]
        self.assertEqual(od.choose(c, tree, src, 0.0)[2], 'b')
        self.assertEqual(od.choose(c, tree, src, 1.0)[2], 'a')

    def test_no_elevated_points(self):
        flat = np.c_[np.random.default_rng(0).uniform(-20, 20, (500, 2)), np.zeros(500)]
        self.assertIsNone(od.elevated(flat))
        self.assertEqual(od.overlap(None, flat, np.eye(4)), 0.0)


class Arms(unittest.TestCase):
    def test_straight_motion(self):
        res = od.scene_arms(*drive(4.0, 3), ('F', 'S', 'K', 'V'), 0.02)
        for a, r in res.items():
            for T in r['relative']:
                self.assertAlmostEqual(T[0][3], 2.0, delta=0.06, msg=a)

    def test_seeds_are_separated(self):
        from v5.odom56 import grid
        s = od.bev_seeds(grid(view(0)), view(2), np.eye(4))
        self.assertAlmostEqual(s[0][0, 3], 2.0, delta=0.41)
        for i in range(len(s)):
            for j in range(i):
                self.assertGreaterEqual(np.abs(s[i][:2, 3] - s[j][:2, 3]).max(), 1.19)


class Frozen(unittest.TestCase):
    def test_scripts_match_the_freeze(self):
        ev.verify_freeze()


class Decisions(unittest.TestCase):
    def test_guard_and_bound(self):
        c = lambda a, hi, g: dict(stratum='all', a=a, b='F', failure_diff=-.01, failure_lo=-.02, failure_hi=hi, rpe_hi=g)
        d = ev.decide([c('V', -.001, .001), c('K', -.001, .006)])
        self.assertTrue(d['D1']['holds'])
        self.assertFalse(d['D2']['holds'])
        self.assertFalse(ev.decide([c('V', 0.0, 0), c('K', -.1, 0)])['D1']['holds'])

    def test_disagree(self):
        self.assertFalse(ev.disagree(shift(1), shift(1.4)))
        self.assertTrue(ev.disagree(shift(1), shift(1.6)))


if __name__ == '__main__':
    unittest.main()
