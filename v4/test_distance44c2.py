"""Unit tests for v4/distance44c2.py and v4/prepare44c2.py. Synthetic data only.
Run: python -m unittest discover -s v4"""
import hashlib, tempfile, unittest
import numpy as np
from v4 import distance44c as D
from v4 import distance44c2 as H
from v4.associate44b import dump
from v4.prepare44c2 import choose
from v4.test_distance44c import TOKEN, car_box, make_root

K = np.array([[100.0, 0, 100], [0, 100, 50], [0, 0, 1]])
C2E = np.eye(4)
C2E[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]     # camera z -> ego x, camera y -> ego -z (looking forward)
C2E[2, 3] = 1.5                                       # 1.5 m above the ground
W, HGT = 200, 100


def grid(u0, u1, v0, v1, step, depth):
    u, v = np.meshgrid(np.arange(u0, u1, step) + .3, np.arange(v0, v1, step) + .3)
    uv = np.c_[u.ravel(), v.ravel()]
    return uv, np.full(len(uv), float(depth))


def scene(fence=True, fence_outside=True, car=True, bottom=61):
    """A car 15 m ahead fills box [80, 50, 121, bottom) (its bottom row meets the ground at about 14.3 m);
    optionally a chain-link fence 8 m ahead with points inside the mask and, if fence_outside, around it."""
    mask = np.zeros((HGT, W), bool)
    mask[50:bottom, 80:121] = True
    parts = []
    if fence:
        parts.append(grid(40, 160, 40, 61, 4, 8.0) if fence_outside else grid(80, 121, 50, bottom, 4, 8.0))
    if car:
        parts.append(grid(82, 119, 52, min(bottom, 60), 3, 15.0))
    uv = np.vstack([p[0] for p in parts])
    z = np.concatenate([p[1] for p in parts])
    return uv, z, [80, 50, 121, bottom], mask


class Geometry(unittest.TestCase):
    def test_ground_depth(self):
        self.assertAlmostEqual(H.ground_depth(K, C2E, 100, 50 + 150 / 10), 10.0)
        self.assertAlmostEqual(H.ground_depth(K, C2E, 30, 50 + 150 / 25), 25.0)   # depth, not range
        self.assertEqual(H.ground_depth(K, C2E, 100, 50), np.inf)                 # horizon
        self.assertEqual(H.ground_depth(K, C2E, 100, 40), np.inf)                 # above it
        flat = C2E.copy()
        flat[2, 3] = 0.0
        self.assertEqual(H.ground_depth(K, flat, 100, 70), np.inf)                # camera on the ground

    def test_contact(self):
        uv, z, box, mask = scene()
        self.assertAlmostEqual(H.contact(mask, box, K, C2E), 150 / 10.5)          # bottom row 60, centre 60.5
        self.assertIsNone(H.contact(mask, [80, 50, 121, HGT - 1], K, C2E))         # box touches the image bottom

    def test_leak(self):
        uv, z, box, mask = scene()
        groups = H.clusters(z, H.select(uv, z, box, mask, 1)[1], 1)
        self.assertEqual(len(groups), 2)
        self.assertGreater(H.leak(uv, z, mask, box, groups[0]), 0.7)              # the fence continues outside
        self.assertEqual(H.leak(uv, z, mask, box, groups[1]), 0.0)                # the car does not
        uv, z, box, mask = scene(fence_outside=False)
        groups = H.clusters(z, H.select(uv, z, box, mask, 1)[1], 1)
        self.assertEqual(H.leak(uv, z, mask, box, groups[0]), 0.0)


class ArmH(unittest.TestCase):
    def pick(self, **kw):
        uv, z, box, mask = scene(**kw)
        s, info = H.arm_h(uv, z, box, mask, 1, K, C2E)
        g = D.nearest_cluster(z, H.select(uv, z, box, mask, 1)[1], 1)
        return z, s, g, info

    def test_see_through_fence_is_skipped(self):
        z, s, g, info = self.pick()
        self.assertTrue(np.all(z[g] == 8.0))                                      # arm G takes the fence
        self.assertTrue(s.any() and np.all(z[s] == 15.0))                         # arm H takes the car
        self.assertEqual(info['chosen'], 1)
        self.assertTrue(info['clusters'][0]['flagged'] and not info['clusters'][1]['flagged'])
        self.assertLess(info['clusters'][0]['ratio'], H.RATIO)

    def test_solid_occluder_is_kept(self):
        z, s, g, info = self.pick(fence_outside=False)                             # nothing around the mask
        self.assertTrue(np.array_equal(s, g))

    def test_no_contact_means_arm_g(self):
        z, s, g, info = self.pick(bottom=HGT)                                       # mask reaches the image bottom
        self.assertIsNone(info['contact'])
        self.assertTrue(np.array_equal(s, g))

    def test_everything_flagged_abstains(self):
        z, s, g, info = self.pick(car=False)
        self.assertTrue(g.any())
        self.assertFalse(s.any())
        self.assertIsNone(info['chosen'])

    def test_first_cluster_is_arm_g(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            z = rng.choice([4.0, 9.0, 20.0], 40) + rng.normal(0, .3, 40)
            region = rng.random(40) < .7
            groups = H.clusters(z, region, 1)
            g = D.nearest_cluster(z, region, 1)
            self.assertTrue(np.array_equal(g, np.isin(np.arange(40), groups[0])) if groups else not g.any())


class Selection(unittest.TestCase):
    def test_halves_and_hash_rule(self):
        def row(scene, t, token):
            return dict(scene=scene, sample_token=token, lidar_us=t,
                        files=dict(LIDAR_TOP=f'samples/LIDAR_TOP/logA__LIDAR_TOP__{t}.pcd.bin'))
        tokens = [f'tok{i}' for i in range(7)]
        rows = [row('scene-2', i, tokens[i]) for i in range(5)] + [row('scene-1', 9, tokens[5]),
                                                                  row('scene-9', 3, tokens[6])]
        out = choose(rows[::-1], {'scene-9'})
        h = lambda t: hashlib.sha256(t.encode()).hexdigest()
        first = min(tokens[:2], key=h)
        second = min(tokens[2:5], key=h)
        self.assertEqual([(o['scene'], o['half'], o['sample_token']) for o in out],
                         [('scene-1', 'second', tokens[5]), ('scene-2', 'first', first), ('scene-2', 'second', second)])
        self.assertEqual(out[0]['log'], 'logA')


def boot_data(gross_first, gross_second, scenes=20):
    pairs, cover = [], []
    for s in range(scenes):
        token = f'{s:032d}'
        for arm, bad in (('A', gross_first), ('B', gross_second)):
            for i in range(10):
                g = i < bad
                pairs.append(dict(scan=token, view=0, instance=i, box=i, label='vehicle', arm=arm, n=5,
                                  err_surface_planar=5.0 if g else 0.1, gross_surface_planar=g))
        for i in range(10):
            cover.append(dict(scan=token, box=i, label='vehicle', visible=True,
                              covered_A=i >= gross_first, covered_B=i >= gross_second))
    return pairs, cover, [[f'{s:032d}'] for s in range(scenes)]


class Statistics(unittest.TestCase):
    def test_identical_arms(self):
        pairs, cover, groups = boot_data(2, 2)
        b = H.bootstrap(pairs, cover, groups, 'A', 'B', draws=200)
        self.assertEqual((b['coverage_diff'], b['gross_rate_diff'], b['mdae_diff']), (0.0, 0.0, 0.0))
        self.assertEqual((b['visible'], b['estimates_first'], b['gross_first']), (200, 200, 40))
        self.assertEqual(b['common_pairs'], 200)

    def test_fewer_gross_errors(self):
        pairs, cover, groups = boot_data(1, 3)
        b = H.bootstrap(pairs, cover, groups, 'A', 'B', draws=500)
        self.assertAlmostEqual(b['gross_rate_diff'], -0.2)
        self.assertAlmostEqual(b['coverage_diff'], 0.2)
        self.assertLess(b['gross_rate_hi'], 0)
        rep = dict(b, contrast='G minus C')
        d = H.decide(dict(b, contrast='H minus G'), rep)
        self.assertEqual(d['H minus G'], 'H better: fewer gross errors, coverage not worse')
        self.assertEqual(d['G minus C (V4.4c replication)'], 'replicated')
        worse = dict(b, contrast='H minus G', coverage_lo=-0.03)
        self.assertEqual(H.decide(worse, rep)['H minus G'], 'no evidence')


class Changes(unittest.TestCase):
    def test_transitions(self):
        from v4.failures44c2 import changes
        def pair(arm, i, n, err):
            g = None if err is None else abs(err) > 1.5
            return dict(scan='s', scene='scene-1', view=0, camera='CAM_FRONT', instance=i, box=i, label='vehicle',
                        box_category='vehicle.car', band='10-20', arm=arm, n=n, ref_surface_planar=12.0,
                        est_surface_planar=None if err is None else 12.0 + err, err_surface_planar=err,
                        gross_surface_planar=g)
        cases = {0: ((5, -6.0), (4, 0.1), 'fixed'), 1: ((5, -6.0), (0, None), 'removed'),
                 2: ((5, 0.1), (3, 9.0), 'broken'), 3: ((5, 0.1), (0, None), 'dropped'),
                 4: ((5, -6.0), (3, 7.0), 'still_gross'), 5: ((5, 0.1), (5, 0.1), None)}
        pairs = []
        for i, (g, h, _) in cases.items():
            pairs += [pair('G_mask_cluster', i, *g), pair(H.ARM, i, *h)]
        rows = {r['instance']: r['transition'] for r in changes(pairs)}
        self.assertEqual(rows, {i: t for i, (_, _, t) in cases.items() if t})


class EndToEnd(unittest.TestCase):
    def test_h_equals_g_without_ground_contact(self):
        with tempfile.TemporaryDirectory() as td:
            root, base = make_root(td)                       # cameras at height 0: no ground contact, no flags
            dump(root / 'v57/reference.json', {TOKEN: [car_box()]})
            tokens, pairs, cover, unmatched, flags = H.run(root, base, [TOKEN])
            g = next(p for p in pairs if p['arm'] == 'G_mask_cluster')
            h = next(p for p in pairs if p['arm'] == H.ARM)
            self.assertEqual((h['n'], h['err_surface_planar']), (g['n'], g['err_surface_planar']))
            self.assertEqual(cover[0]['covered_' + H.ARM], cover[0]['covered_G_mask_cluster'])
            self.assertTrue(flags and all(f['contact'] is None and not f['flagged'] for f in flags))
            rows, cov = D.summarize(pairs, cover, H.ARMS)
            self.assertTrue(any(r['arm'] == H.ARM for r in cov))


if __name__ == '__main__':
    unittest.main()
