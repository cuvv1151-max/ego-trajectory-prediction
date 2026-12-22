"""Unit tests for V5.9-5.11 (synthetic scans only, no data files)."""
import math
import unittest
import numpy as np
from v5 import odom59, eval59
from v5 import track58 as tk

IDENTITY = dict(rotation=[1.0, 0.0, 0.0, 0.0], translation=[0.0, 0.0, 0.0])


def world_points(seed=0):
    """A street with two walls, pillars and a ground plane, in world coordinates."""
    rng = np.random.default_rng(seed)
    parts = []
    x = rng.uniform(-30, 60, 6000)
    parts.append(np.c_[x, np.full_like(x, 8.0) + rng.normal(0, 0.01, x.size), rng.uniform(0, 4, x.size)])
    parts.append(np.c_[x, np.full_like(x, -9.0) + rng.normal(0, 0.01, x.size), rng.uniform(0, 4, x.size)])
    for cx, cy in ((5, 4), (15, -5), (25, 5), (35, -4), (-5, -6), (45, 3), (12, 6), (30, -7)):
        a = rng.uniform(0, 2 * math.pi, 400)
        parts.append(np.c_[cx + 0.4 * np.cos(a), cy + 0.4 * np.sin(a), rng.uniform(0, 3, 400)])
        parts.append(np.c_[cx + rng.uniform(-1, 1, 300), cy + rng.uniform(-1, 1, 300), np.full(300, 3.0)])
    g = rng.uniform([-30, -9, 0], [60, 8, 0], (8000, 3))
    g[:, 2] = -1.8 + rng.normal(0, 0.01, len(g))
    parts.append(g)
    return np.vstack(parts)


def scans(n=5, step=1.0):
    w = world_points()
    out = []
    for k in range(n):
        p = w - [k * step, 0, 0]
        r = np.linalg.norm(p, axis=1)
        out.append(p[(r > 2.6) & (r < 49)])
    return out


class Chain(unittest.TestCase):
    def test_recovers_straight_motion(self):
        s = scans()
        res = odom59.chain(s, [IDENTITY] * len(s), [0.5 * k for k in range(len(s))])
        steps = [eval59.motion(r) for r in res['relative']]
        for (xy, yaw) in steps:
            self.assertAlmostEqual(xy[0], 1.0, delta=0.05)
            self.assertAlmostEqual(xy[1], 0.0, delta=0.05)
            self.assertLess(abs(yaw), 0.005)
        self.assertEqual(res['flagged'], [False] * (len(s) - 1))
        self.assertEqual(res['kept'], [1.0] * (len(s) - 1))

    def test_threshold_above_any_support_uses_the_guess(self):
        s = scans(4)
        res = odom59.chain(s, [IDENTITY] * len(s), [0.5 * k for k in range(len(s))], threshold=1.01)
        self.assertEqual(res['flagged'], [True] * 3)
        for r in res['relative']:          # constant motion from identity stays identity
            np.testing.assert_allclose(np.asarray(r), np.eye(4), atol=1e-9)
        self.assertTrue(all(r is not None for r in res['rejected']))

    def test_removal_lowers_kept_share(self):
        s = scans(3)
        remove = [np.arange(0, 2000) for _ in s]
        res = odom59.chain(s, [IDENTITY] * len(s), [0.0, 0.5, 1.0], remove=remove)
        for k, kept in enumerate(res['kept']):
            self.assertAlmostEqual(kept, 1 - 2000 / len(s[k + 1]), places=4)


class Moving(unittest.TestCase):
    def test_moving_instance_matched_to_fast_track(self):
        toks = [f't{k}' for k in range(6)]
        ego = {t: (np.array([5.0 * k * 0.5, 0.0]), 0.0, 0.5 * k) for k, t in enumerate(toks)}
        fast = lambda k: np.array([20 + 8 * 0.5 * k, 3.0])       # 8 m/s in the world, 3 m/s relative
        still = np.array([30.0, -4.0])
        objects = {t: [list(fast(k)), list(still)] for k, t in enumerate(toks)}
        inst = {t: [(0, fast(k) + [0.3, 0], np.array([1, 2])), (0, still, np.array([3]))] for k, t in enumerate(toks)}
        moving = odom59.moving_instances(toks, ego, objects, ego, inst)
        self.assertEqual(moving['t0'], [])                          # one hit: no velocity yet
        for t in toks[2:]:
            self.assertEqual(moving[t], [0])


class Scoring(unittest.TestCase):
    def test_pair_and_scene_tables(self):
        order = {'s': ['a', 'b', 'c']}
        ego = {'a': (np.array([0.0, 0.0]), 0.0, 0.0), 'b': (np.array([1.0, 0.0]), 0.0, 0.5),
               'c': (np.array([2.0, 0.0]), 0.0, 1.0)}

        def T(x, yaw=0.0):
            m = np.eye(4)
            m[:2, :2] = tk.rot2(yaw)
            m[0, 3] = x
            return m.tolist()
        data = {'scenes': {'s': dict(tokens=['a', 'b', 'c'], relative=[T(1.0), T(1.0, math.radians(2))],
                                     support=[0.6, 0.6], failed=[False, False], seconds=[0.1, 0.1])}}
        rows = eval59.pair_table(order, ego, data)
        self.assertFalse(rows[0]['fail'])
        self.assertTrue(rows[1]['fail'])                            # 2 degrees > 1 degree
        self.assertAlmostEqual(rows[1]['e_yaw'], 2.0, places=6)
        sc = eval59.scene_table(order, ego, data)[0]
        self.assertAlmostEqual(sc['path_m'], 2.0)
        self.assertIsNone(sc['drift_pct'])                          # path shorter than MIN_PATH

    def test_bootstrap_weights_pairs(self):
        v = np.array([[1.0], [0.0], [0.0], [0.0]])
        scene = np.array(['x', 'x', 'y', 'y'])
        pt, lo, hi = eval59.scene_bootstrap(v, scene, ['x', 'y'], draws=200)
        self.assertAlmostEqual(pt[0], 0.25)
        self.assertLessEqual(lo[0], pt[0])
        self.assertGreaterEqual(hi[0], pt[0])


class Decisions(unittest.TestCase):
    def test_upper_bounds_decide(self):
        row = lambda name, f, r: dict(comparison=name, failure_rate_diff=f[0], failure_lo=f[1], failure_hi=f[2],
                                      rpe_clipped_diff=r[0], rpe_lo=r[1], rpe_hi=r[2])
        d = eval59.decide([row('D1', (-0.003, -0.006, -0.001), (0, 0, 0)), row('D2', (0, 0, 0), (0.0004, -0.0002, 0.001)),
                           row('D3', (0, 0, 0), (-0.001, -0.002, -0.0001))])
        self.assertTrue(d['D1']['holds'])
        self.assertFalse(d['D2']['holds'])
        self.assertEqual(d['D2']['conclusion'], 'no evidence')
        self.assertTrue(d['D3']['holds'])


class Selection(unittest.TestCase):
    def test_seen_logs_excluded(self):
        from v5 import prepare59
        cam = lambda log: dict(files=dict(CAM_FRONT=f'samples/CAM_FRONT/{log}__CAM_FRONT__1.jpg'))
        manifest = [dict(scene='s1', **cam('old')), dict(scene='s2', **cam('new')), dict(scene='s2', **cam('new'))]
        scenes = {'1': dict(name='s1', nbr_samples=1, description='rain'),
                  '2': dict(name='s2', nbr_samples=2, description='Rain, peds')}
        sel = prepare59.selection(manifest, scenes, {'old'})
        self.assertEqual(sel['test_scenes'], ['s2'])
        self.assertEqual(sel['test_rain_scenes'], ['s2'])
        self.assertFalse(sel['valid'])                              # fewer than 40 scenes


if __name__ == '__main__':
    unittest.main()
