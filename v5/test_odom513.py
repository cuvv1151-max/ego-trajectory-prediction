"""Unit tests for V5.13 (synthetic scans only, no data files)."""
import math
import unittest
import numpy as np
from v5 import eval513 as ev, odom513 as od, scans513 as sc
from v5.odometry import voxel
from v5.test_odom59 import world_points

W = world_points()


def view(x):
    p = W - [x, 0, 0]
    r = np.linalg.norm(p, axis=1)
    return p[(r > 2.6) & (r < 49)]


def drive(v, n=4, sweeps=9):
    keys = [view(v * .5 * k) for k in range(n)]
    ts = [.5 * k for k in range(n)]
    st = [[.5 * k + .05 * (j + 1) for j in range(sweeps)] for k in range(n)]
    sw = [[voxel(view(v * t), .5) for t in s] for s in st]
    return keys, ts, sw, st


class Arms(unittest.TestCase):
    def test_straight_motion(self):
        res = od.scene_arms(*drive(4.0), ('F', 'P', 'S'), 0.46)
        for a, r in res.items():
            for T in r['relative']:
                self.assertAlmostEqual(T[0][3], 2.0, delta=0.06, msg=a)
                self.assertAlmostEqual(T[1][3], 0.0, delta=0.06, msg=a)
        self.assertEqual(res['P']['how'][0], 'seed')           # no history at the first pair
        self.assertEqual(set(res['P']['how'][1:]), {'prior'})
        self.assertEqual(set(res['S']['how']), {'sweeps'})

    def test_threshold_falls_back_to_f(self):
        res = od.scene_arms(*drive(4.0, 3), ('F', 'P'), 1.01)
        self.assertEqual(res['P']['relative'], res['F']['relative'])
        self.assertEqual(res['P']['how'], res['F']['how'])

    def test_scaled_motion(self):
        T = od.rotz(10)
        T[0, 3] = 2
        h = od.scaled(T, .5)
        self.assertAlmostEqual(math.degrees(math.atan2(h[1, 0], h[0, 0])), 5)
        self.assertAlmostEqual(h[0, 3], 1)


class Scoring(unittest.TestCase):
    def test_not_moving_failure(self):
        q = [1.0, 0, 0, 0]
        s = dict(part=6, description='Rain', reference=[dict(translation=[4.0 * k, 0, 0], rotation=q) for k in range(3)])
        still, right = np.eye(4).tolist(), np.eye(4)
        right[0, 3] = 4
        arm = dict(relative=[still, right.tolist()], how=['seed'] * 2, support=[.7] * 2, seconds=[.1] * 2)
        rows, drift = ev.scene_rows('x', s, {'F': arm})
        self.assertEqual([r['F_stuck'] for r in rows], [True, False])
        self.assertTrue(rows[0]['rain'])
        self.assertIsNone(drift['F'])                           # path under 20 m

    def test_decisions_need_the_guard(self):
        def c(stratum, a, b, fhi, rhi):
            return dict(stratum=stratum, a=a, b=b, failure_diff=-.01, failure_lo=-.02, failure_hi=fhi, rpe_diff=0.0, rpe_hi=rhi)
        rows = [c('all', 'P', 'F', -.001, 0), c('part03', 'P', 'F', 0, .006), c('all', 'S', 'F', -.001, 0),
                c('part03', 'S', 'F', 0, .001), c('all', 'S', 'P', .001, 0)]
        d = ev.decide(rows)
        self.assertEqual([d[k]['holds'] for k in ('D1', 'D2', 'D3')], [False, True, False])

    def test_stream_order(self):
        r = [dict(timestamp=t, is_key_frame=k) for t, k in ((5, False), (1, False), (2, True), (4, True), (3, False))]
        self.assertEqual([x['timestamp'] for x in sc.order_stream(r)], [2, 3, 4])


if __name__ == '__main__':
    unittest.main()
