"""Unit tests for v4/distance44c.py. Synthetic data only. Run: python -m unittest discover -s v4"""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from v4 import distance44c as D
from v4.associate44b import WEIGHT, dump, sha
from v4.audit import CAMS

TOKEN = 'c' * 32
IDENT = dict(rotation=[1.0, 0.0, 0.0, 0.0])
FORWARD = dict(rotation=[0.5, -0.5, 0.5, -0.5])   # camera z along ego +x, as nuScenes CAM_FRONT


def make_root(td, lidar_offset=(1.0, 0.0, 0.0)):
    """One frame. Points 0-9 sit on the near face of a car box centred 12 m ahead in the ego frame;
    every camera sees them. A segment instance with a full mask covers them."""
    root, base = Path(td) / 'root', Path(td) / 'v41'
    kit, scan_dir, seg = root / 'v57/pilot', root / 'v57' / TOKEN, root / 'v44a/segment'
    for p in (kit / 'images', scan_dir, seg, base / 'meta'):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    face = np.c_[np.full(10, 10.0), rng.uniform(-.8, .8, 10), rng.uniform(.2, 1.2, 10)]   # ego frame
    far = np.array([[30.0, 0.0, 1.0], [30.5, 0.2, 1.0], [31.0, -0.2, 1.0]])
    pts_e = np.vstack([face, far])
    pts_l = pts_e - np.array(lidar_offset)                    # lidar frame = ego shifted by the mount
    cal = [dict(token='cl', translation=list(lidar_offset), **IDENT)]
    poses = {'pl': dict(token='pl', translation=[0.0, 0.0, 0.0], **IDENT)}
    rows = [dict(token='l', sample_token=TOKEN, ego_pose_token='pl', calibrated_sensor_token='cl',
                 filename=f'samples/LIDAR_TOP/{TOKEN}.bin')]
    tasks, seg_rows = [], []
    for i, cam in enumerate(CAMS):
        cal.append(dict(token='c' + cam, translation=[0.0, 0.0, 0.0], **FORWARD, camera_intrinsic=np.eye(3).tolist()))
        poses['p' + cam] = dict(token='p' + cam, translation=[0.0, 0.0, 0.0], **IDENT)
        name = f'{cam}_{i}.jpg'
        rows.append(dict(token='r' + cam, sample_token=TOKEN, ego_pose_token='p' + cam,
                         calibrated_sensor_token='c' + cam, filename=f'samples/{cam}/{name}'))
        img = kit / 'images' / name
        img.write_bytes(bytes([i, 1, 2]))
        task = dict(token=TOKEN, camera=cam, image='images/' + name, sha256=sha(img))
        tasks.append(task)
        ids = np.arange(13)
        uv = np.c_[np.linspace(10, 50, 13), np.full(13, 20.0)]
        z = pts_e[:, 0].copy()                                 # camera at the ego origin looking along +x
        np.savez(scan_dir / (cam + '.npz'), ids=ids, uv=uv, z=z, size=[64, 48])
        boxes = [dict(category='car', score=.9, xyxy=[5, 10, 41, 30])] if i == 1 else []
        if boxes:
            np.savez(seg / f'{i:03}.npz', masks=np.ones((1, 48, 64), bool))
        seg_rows.append(dict(task=task, size=[64, 48], boxes=boxes))
    np.savez(scan_dir / 'scan.npz', points=pts_l, world=np.eye(4) @ np.r_[np.c_[np.eye(3), lidar_offset], [[0, 0, 0, 1]]])
    dump(kit / 'tasks.json', tasks)
    dump(seg / 'predictions.json', dict(task='segment', sha256=WEIGHT, rows=seg_rows))
    (base / 'subset.json').write_text(json.dumps([{TOKEN: rows}, poses]))
    (base / 'meta/calibrated_sensor.json').write_text(json.dumps(cal))
    return root, base


def car_box(centre=(12.0, 0.0, 0.7), size=(1.9, 4.4, 1.6)):
    return dict(category='vehicle.car', translation=list(centre), rotation=[1.0, 0.0, 0.0, 0.0], size=list(size))


class Helpers(unittest.TestCase):
    def test_bands_and_gross_rule(self):
        self.assertEqual([D.band(x) for x in (0, 9.99, 10, 29.9, 30, 49.9, 50, 80)],
                         ['0-10', '0-10', '10-20', '20-30', '30-50', '30-50', '50+', '50+'])
        self.assertFalse(D.gross(1.5, 5))
        self.assertTrue(D.gross(1.51, 5))
        self.assertFalse(D.gross(-2.9, 20))       # 0.15 * 20 = 3 m
        self.assertTrue(D.gross(3.1, 20))

    def test_nearest_cluster(self):
        z = np.array([5.0, 5.1, 9.0, 9.2, 9.3, 9.4, 20.0, 20.1, 20.2])
        region = np.ones(9, bool)
        self.assertEqual(np.flatnonzero(D.nearest_cluster(z, region, 1)).tolist(), [2, 3, 4, 5])   # 2-point cluster skipped
        region[2:6] = False
        self.assertEqual(np.flatnonzero(D.nearest_cluster(z, region, 1)).tolist(), [6, 7, 8])
        self.assertFalse(D.nearest_cluster(z, np.zeros(9, bool), 1).any())
        z2 = np.array([10.0, 10.5, 11.0, 11.5])    # 0.5 m steps stay together for people (gap limit 0.6 m)
        self.assertEqual(D.nearest_cluster(z2, np.ones(4, bool), 2).sum(), 4)
        z3 = np.array([10.0, 10.7, 11.4, 12.1])    # 0.7 m steps split for people (0.6 m), not for vehicles (1.6 m)
        self.assertFalse(D.nearest_cluster(z3, np.ones(4, bool), 2).any())
        self.assertEqual(D.nearest_cluster(z3, np.ones(4, bool), 1).sum(), 4)

    def test_greedy_is_one_to_one_with_fixed_ties(self):
        out = D.greedy([(5, 0, 0), (5, 1, 0), (4, 0, 1), (3, 1, 1), (9, 2, 2)])
        self.assertEqual(out, [(2, 2, 9), (0, 0, 5), (1, 1, 3)])

    def test_planar_distance_uses_the_lidar_mount(self):
        l2e = np.eye(4)
        l2e[:3, 3] = [1.0, 0.0, 1.8]
        self.assertAlmostEqual(float(D.planar(np.array([[3.0, 4.0, -1.0]]), l2e)[0]), np.hypot(4, 4))


class FailureKinds(unittest.TestCase):
    def test_kind_of(self):
        from v4.failures44c import kind_of
        m = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)        # matched box
        o = np.array([0, 0, 0, 1, 1, 0, 0, 0], bool)        # other boxes
        pick = lambda *i: np.isin(np.arange(8), i)
        self.assertEqual(kind_of(pick(), m, o, 0)[0], 'abstain')
        self.assertEqual(kind_of(pick(0, 1, 5), m, o, -3)[0], 'own_object')
        self.assertEqual(kind_of(pick(3, 4, 0), m, o, 2)[0], 'other_object')
        self.assertEqual(kind_of(pick(5, 6, 7, 0), m, o, -4)[0], 'occluder_in_front')
        self.assertEqual(kind_of(pick(5, 6, 7, 0), m, o, 4)[0], 'background_behind')


class EndToEnd(unittest.TestCase):
    def test_estimates_ignore_references_and_scores_match_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            root, base = make_root(td)
            self.assertFalse((root / 'v57/reference.json').exists())
            tokens, scans, views, objects, have_det = D.estimate(root, base, [TOKEN])   # no reference file needed
            self.assertFalse(have_det)
            car = next(o for o in objects if o['source'] == 'segment')
            g = car['est']['G_mask_cluster']
            self.assertEqual(g['n'], 10)                                  # nearest cluster: the near face
            self.assertAlmostEqual(g['surface_planar'], float(np.median(np.hypot(10.0, scans[TOKEN]['points'][:10, 1]))))
            self.assertAlmostEqual(g['centre_planar'], g['surface_planar'] + D.PRIOR['car'])
            dump(root / 'v57/reference.json', {TOKEN: [car_box(), dict(car_box((30.5, 0, 1)), category='vehicle.trailer')]})
            pairs, cover, unmatched = D.score(root, tokens, scans, views, objects)
            g_pair = next(p for p in pairs if p['arm'] == 'G_mask_cluster')
            self.assertEqual((g_pair['box'], g_pair['visible_points'], g_pair['matched_points']), (0, 10, 10))
            self.assertAlmostEqual(g_pair['err_surface_planar'], 0.0)
            self.assertAlmostEqual(g_pair['err_surface_camz'], 0.0)
            self.assertAlmostEqual(g_pair['ref_centre_planar'], 12.0)
            self.assertAlmostEqual(g_pair['ref_centre_camz'], 12.0)
            self.assertEqual(g_pair['band'], '10-20')
            self.assertEqual(len(cover), 1)                               # the trailer is not scored
            self.assertTrue(cover[0]['visible'] and cover[0]['matched_segment'] and cover[0]['covered_G_mask_cluster'])
            self.assertEqual(unmatched, [])
            rows, cov = D.summarize(pairs, cover, D.SEG_ARMS)
            r = next(r for r in cov if r['arm'] == 'G_mask_cluster' and r['band'] == 'all' and r['label'] == 'vehicle')
            self.assertEqual((r['visible'], r['matched'], r['covered']), (1, 1, 1))

    def test_pose_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root, base = make_root(td)
            with np.load(root / 'v57' / TOKEN / 'scan.npz') as f:
                pts = f['points']
            np.savez(root / 'v57' / TOKEN / 'scan.npz', points=pts, world=np.eye(4))
            with self.assertRaises(ValueError):
                D.estimate(root, base, [TOKEN])

    def test_wrong_frame_list_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root, base = make_root(td)
            with self.assertRaises(ValueError):
                D.estimate(root, base, ['d' * 32])

    def test_bootstrap_identical_arms_give_zero(self):
        pairs = [dict(scan=t, view=0, instance=i, box=i, arm=a, label='vehicle', err_surface_planar=e)
                 for t in ('s1', 's2') for i, e in enumerate((0.1, -0.3)) for a in ('X', 'Y')]
        cover = [dict(scan=t, label='vehicle', visible=True, covered_X=True, covered_Y=True) for t in ('s1', 's2')]
        b = D.bootstrap(pairs, cover, ['s1', 's2'], 'X', 'Y', draws=200)
        self.assertEqual((b['coverage_diff'], b['coverage_lo'], b['coverage_hi'], b['mdae_diff']), (0.0, 0.0, 0.0, 0.0))
        self.assertFalse(b['first_better'])


if __name__ == '__main__':
    unittest.main()
