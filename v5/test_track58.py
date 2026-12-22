"""Unit tests for the V5.8 tracker and evaluation (synthetic scenes only, no data files)."""
import math
import unittest
import numpy as np
from v5 import track58 as tk
from v5 import eval58 as ev


def scene(n=12, dt=0.5, ego_v=(5.0, 0.0), objects=(), yaw_rate=0.0, drop=()):
    """Tokens, reference ego poses and per-token world detections. objects: list of functions time -> world xy."""
    toks = [f't{k}' for k in range(n)]
    ego, objs = {}, {}
    xy, yaw = np.zeros(2), 0.0
    for k, t in enumerate(toks):
        time = k * dt
        if k:
            xy = xy + tk.rot2(yaw) @ np.asarray(ego_v) * dt
            yaw += yaw_rate * dt
        ego[t] = (xy.copy(), yaw, time)
        objs[t] = [list(f(time)) for j, f in enumerate(objects) if (k, j) not in drop]
    return toks, ego, objs


class Frames(unittest.TestCase):
    def test_vehicle_round_trip(self):
        pose = (np.array([3.0, -2.0]), 0.7)
        p = np.array([[10.0, 4.0], [-1.0, 2.5]])
        np.testing.assert_allclose(tk.from_vehicle(tk.to_vehicle(p, pose), pose), p, atol=1e-12)

    def test_compose_planar(self):
        def se3(x, y, a):
            T = np.eye(4)
            T[:2, :2] = tk.rot2(a)
            T[:2, 3] = x, y
            return T
        poses = tk.compose([se3(1, 0, 0.1), se3(2, 0.5, -0.05)])
        self.assertEqual(len(poses), 3)
        np.testing.assert_allclose(poses[1][0], [1, 0])
        np.testing.assert_allclose(poses[2][0], np.array([1, 0]) + tk.rot2(0.1) @ [2, 0.5], atol=1e-12)
        self.assertAlmostEqual(poses[2][1], 0.05)

    def test_odometry_frames_match_world_when_exact(self):
        toks, ego, objs = scene(objects=[lambda t: (30.0, 2.0), lambda t: (8 + 6 * t, -1.5)], yaw_rate=0.1)
        out_t, _ = tk.run_tracker(tk.world_frames(toks, ego, objs), tk.FROZEN)
        out_o, _ = tk.run_tracker(tk.odometry_frames(toks, ego, objs, ego), tk.FROZEN)
        for t in toks:
            a = sorted(tuple(np.round(r['xy'], 9)) for r in out_t[t])
            b = sorted(tuple(np.round(r['xy'], 9)) for r in out_o[t])
            self.assertEqual(a, b)


class Tracker(unittest.TestCase):
    def test_static_car_one_track(self):
        toks, ego, objs = scene(objects=[lambda t: (40.0, 3.0)])
        out, _ = tk.run_tracker(tk.world_frames(toks, ego, objs), tk.FROZEN)
        self.assertEqual(out['t0'], [])                    # one hit: not yet confirmed
        ids = {r['id'] for t in toks[1:] for r in out[t]}
        self.assertEqual(ids, {0})
        self.assertLess(np.linalg.norm(out[toks[-1]][0]['v']), 1e-9)

    def test_accelerating_lead_kept_where_two_frame_association_breaks(self):
        # lead starts co-moving with the ego car, then pulls away at 3 m/s^2: relative speed passes 7 m/s
        lead = lambda t: (10 + 5 * t + (1.5 * (t - 1) ** 2 if t > 1 else 0.0), 0.0)
        toks, ego, objs = scene(n=14, objects=[lead])
        frames = tk.world_frames(toks, ego, objs)
        out_t, _ = tk.run_tracker(frames, tk.Params(sigma=0.3, q=4.0, gate=3.5, coast=0))
        out_b, _ = tk.chain_b(frames)
        self.assertEqual({r['id'] for t in toks[1:] for r in out_t[t]}, {0})
        self.assertTrue(any(not out_b[t] for t in toks[1:]))   # B loses the association at some keyframe

    def test_coasting_bridges_one_missed_frame(self):
        toks, ego, objs = scene(objects=[lambda t: (20.0 + 5 * t, 0.5)], drop={(5, 0)})
        frames = tk.world_frames(toks, ego, objs)
        out, _ = tk.run_tracker(frames, tk.Params(coast=1, output_coasted=True))
        self.assertEqual(len(out['t5']), 1)
        self.assertFalse(out['t5'][0]['hit'])
        self.assertEqual({r['id'] for t in toks[1:] for r in out[t]}, {0})
        np.testing.assert_allclose(out['t5'][0]['xy'], [20 + 5 * 2.5, 0.5], atol=0.05)
        out0, _ = tk.run_tracker(frames, tk.Params(coast=0))
        self.assertEqual(out0['t5'], [])
        self.assertGreater(len({r['id'] for t in toks[1:] for r in out0[t]}), 1)

    def test_history_has_frame_before_confirmation(self):
        toks, ego, objs = scene(objects=[lambda t: (20.0, 0.0)])
        out, hist = tk.run_tracker(tk.world_frames(toks, ego, objs), tk.FROZEN)
        self.assertIn('t0', hist[0])
        self.assertIn('t1', hist[0])


class Leads(unittest.TestCase):
    def test_tracked_lead_equals_v45_with_perfect_detections(self):
        from v4 import lead45
        lead = lambda t: (12 + 4 * t, 0.3)        # relative speed -1 m/s, inside the V4.5 gate
        toks, ego, objs = scene(n=8, objects=[lead, lambda t: (25.0, 8.0)])
        frames = tk.world_frames(toks, ego, objs)
        out, hist = tk.run_tracker(frames, tk.FROZEN)
        pos = tk.positions(hist, raw=True)
        for k in range(4, 8):
            h = toks[k - 4:k + 1]
            dt3 = ego[h[-1]][2] - ego[h[-2]][2]
            a, _ = tk.lead_features(h, ego, out, pos, dt3)
            b, _ = lead45.lead_features(h, ego, objs, dt3)
            for c in tk.LEAD_COLS:
                self.assertAlmostEqual(a[c], b[c], places=9, msg=(k, c))

    def test_chain_b_uses_the_v45_rule(self):
        from v4 import lead45
        rng = np.random.default_rng(3)
        for _ in range(200):
            q = rng.uniform(-10, 10, 2)
            disp = rng.uniform(-4, 4, 2)
            cands = [rng.uniform(-10, 10, 2) for _ in range(4)]
            j = tk.associate(q, disp, cands)
            ref = lead45.associate(q, np.zeros(2) + disp, np.zeros(2), cands)
            self.assertEqual(j is None, ref is None)
            if j is not None:
                np.testing.assert_array_equal(cands[j], ref)


class Metrics(unittest.TestCase):
    def test_match_ignore_and_false(self):
        preds = [dict(xy=np.array([10.0, 0.0])), dict(xy=np.array([20.0, 0.0])), dict(xy=np.array([30.0, 5.0]))]
        valid = [('a', np.array([10.5, 0.0]))]
        ignore = [('b', np.array([21.0, 0.0]))]
        pairs, fp = ev.match_frame(preds, valid, ignore)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 0)])
        self.assertEqual(fp, [2])

    def test_balanced_accuracy_and_bootstrap(self):
        self.assertAlmostEqual(ev.balanced(np.array([8, 10, 45, 50])), 0.5 * (0.8 + 0.9))
        ta = {'s1': np.array([9, 10, 9, 10]), 's2': np.array([8, 10, 10, 10])}
        tb = {'s1': np.array([5, 10, 9, 10]), 's2': np.array([6, 10, 10, 10])}
        point, lo, hi = ev.bootstrap_ba(ta, tb, ['s1', 's2'], draws=500)
        self.assertAlmostEqual(point, 0.5 * (17 / 20 - 11 / 20))
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)

    def test_annotation_velocity_central_difference(self):
        order = {'s': ['a', 'b', 'c']}
        ego = {'a': (None, 0, 0.0), 'b': (None, 0, 0.5), 'c': (None, 0, 1.0)}
        ann = {t: [dict(instance='i', translation=[x, 0.0, 0.0])] for t, x in zip('abc', (0.0, 1.0, 3.0))}
        v = ev.annotation_velocity(order, ego, ann)
        np.testing.assert_allclose(v[('b', 'i')], [3.0, 0.0])
        np.testing.assert_allclose(v[('a', 'i')], [2.0, 0.0])
        np.testing.assert_allclose(v[('c', 'i')], [4.0, 0.0])

    def test_text_sha_ignores_crlf(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a', Path(d) / 'b'
            a.write_bytes(b'x = 1\nprint(x)\n')
            b.write_bytes(b'x = 1\r\nprint(x)\r\n')
            self.assertEqual(ev.text_sha(a), ev.text_sha(b))


class Prepare(unittest.TestCase):
    def test_members_and_selection(self):
        import io, json, tarfile, tempfile
        from pathlib import Path
        from v5 import prepare58 as pr
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tgz = d / 'k.tgz'
            with tarfile.open(tgz, 'w:gz') as tar:
                for name in ('samples/LIDAR_TOP/x.bin', 'samples/CAM_FRONT/y.jpg', 'sweeps/LIDAR_TOP/z.bin'):
                    info = tarfile.TarInfo(name)
                    info.size = 3
                    tar.addfile(info, io.BytesIO(b'abc'))
            self.assertEqual(pr.members(tgz), ['samples/CAM_FRONT/y.jpg', 'samples/LIDAR_TOP/x.bin'])
            part08 = d / 'm.jsonl'
            part08.write_text(json.dumps(dict(files=dict(CAM_FRONT='samples/CAM_FRONT/logA__CAM_FRONT__1.jpg')))
                              + '\n', encoding='utf8')
            cam = lambda log, k: dict(files=dict(CAM_FRONT=f'samples/CAM_FRONT/{log}__CAM_FRONT__{k}.jpg'))
            manifest = ([dict(scene='s1', **cam('logA', k)) for k in range(2)] +
                        [dict(scene='s2', **cam('logB', k)) for k in range(2)] +
                        [dict(scene='s3', **cam('logB', k)) for k in range(1)])
            scenes = {'1': dict(name='s1', nbr_samples=2, description='day'),
                      '2': dict(name='s2', nbr_samples=2, description='Night, rain'),
                      '3': dict(name='s3', nbr_samples=3, description='x')}
            sel = pr.selection(manifest, scenes, part08)
            self.assertEqual(sel['test_scenes'], ['s2'])           # s1 shares a log with part 08, s3 incomplete
            self.assertEqual(sel['reserved_scenes'], ['s1', 's3'])
            self.assertEqual(sel['incomplete_scenes'], ['s3'])
            self.assertEqual(sel['test_night_scenes'], ['s2'])
            self.assertEqual(sel['test_keyframes'], 2)


if __name__ == '__main__':
    unittest.main()
