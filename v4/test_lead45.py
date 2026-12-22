"""Unit tests for v4/lead45.py and v4/frames45.py. Synthetic data only. Run: python -m unittest discover -s v4"""
import json, math, tempfile, unittest
from pathlib import Path
import numpy as np
from v4 import lead45 as L
from v4.associate44b import dump
from v4.test_distance44c import TOKEN, make_root


def drive(n=14, lead_speed=6.0, ego_speed=8.0, heading=0.3, start=25.0):
    """Ego driving along a heading at constant speed; a lead car ahead on the same line; a parked car
    3 m to the side; another car behind. Returns the inputs of src.features.motion and the same scene
    as world positions per keyframe (what perfect perception would give)."""
    c, s = math.cos(heading), math.sin(heading)
    fwd, left = np.array([c, s]), np.array([-s, c])
    samples = {'sc': []}
    poses, objects, percept = {}, {}, {}
    for i in range(n):
        tok = f't{i:02}'
        t = 0.5 * i + (0.02 if i % 3 == 0 else 0.0)
        ego = np.array([100.0, 50.0]) + fwd * ego_speed * t
        samples['sc'].append((int(t * 1e6), tok))
        poses[tok] = (ego.tolist(), heading, int(t * 1e6))
        lead = np.array([100.0, 50.0]) + fwd * (start + lead_speed * t) + left * 0.4
        parked = np.array([100.0, 50.0]) + fwd * 60.0 + left * 3.2
        behind = ego - fwd * 8.0
        objects[tok] = {'lead': lead.tolist(), 'parked': parked.tolist(), 'behind': behind.tolist()}
        percept[tok] = [lead.tolist(), parked.tolist(), behind.tolist()]
    return samples, poses, objects, percept


class Features(unittest.TestCase):
    def check_same(self, **kw):
        from src.features.motion import features
        samples, poses, objects, percept = drive(**kw)
        data = features(samples, poses, objects)
        self.assertGreater(len(data['T']), 0)
        tokens = [t for _, t in sorted(samples['sc'])]
        ego = {t: (np.array(poses[t][0]), poses[t][1], poses[t][2] / 1e6) for t in tokens}
        for n, t in enumerate(data['T']):
            k = tokens.index(t)
            cols, key = L.lead_features(tokens[k - 4:k + 1], ego, percept, data['X'][n, 11])
            for c in L.LEAD_COLS:
                self.assertAlmostEqual(cols[c], data['X'][n, c], places=6, msg=f'column {c} window {t}')
        return data

    def test_perfect_perception_reproduces_the_annotation_features(self):
        data = self.check_same()
        self.assertTrue(np.all(data['X'][:, 12] == 1) and np.all(data['X'][:, 19] == 1))

    def test_stationary_lead(self):
        self.check_same(lead_speed=0.0)

    def test_lead_faster_than_ego(self):
        self.check_same(lead_speed=9.0, ego_speed=5.0)          # 4 m/s apart: co-moving hypothesis

    def test_beyond_the_gate_is_not_confirmed(self):
        samples, poses, objects, percept = drive(lead_speed=13.0, ego_speed=5.0, start=10.0)   # 8 m/s apart
        tokens = [t for _, t in sorted(samples['sc'])]
        ego = {t: (np.array(poses[t][0]), poses[t][1], poses[t][2] / 1e6) for t in tokens}
        cols, key = L.lead_features(tokens[0:5], ego, percept, ego[tokens[4]][2] - ego[tokens[3]][2])
        self.assertIsNone(key)
        self.assertTrue(all(v == 0 for v in cols.values()))

    def test_no_candidate_gives_zeros(self):
        cols, key = L.lead_features(['a', 'b', 'c', 'd', 'e'], {t: (np.zeros(2), 0.0, i * .5) for i, t in
                                                                 enumerate('abcde')}, {'e': [[50.0, 0.0], [5.0, 3.0]]}, .5)
        self.assertIsNone(key)
        self.assertTrue(all(v == 0 for v in cols.values()))

    def test_unconfirmed_lead_is_dropped(self):
        ego = {t: (np.array([i * 4.0, 0]), 0.0, i * .5) for i, t in enumerate('abcde')}
        cols, key = L.lead_features(list('abcde'), ego, {'e': [[30.0, 0.5]]}, .5)
        self.assertIsNone(key)
        self.assertTrue(all(v == 0 for v in cols.values()))

    def test_nearest_confirmed_car_is_the_lead(self):
        ego = {t: (np.array([i * 4.0, 0]), 0.0, i * .5) for i, t in enumerate('abcde')}
        objs = {'e': [[24.0, 0.3], [40.0, -0.5]], 'd': [[36.2, -0.5]]}       # the nearer car appears only now
        cols, key = L.lead_features(list('abcde'), ego, objs, .5)
        self.assertEqual(key, (40.0, -0.5))
        self.assertEqual((cols[12], cols[13], cols[15], cols[19]), (1.0, 24.0, 1.0, 0.0))
        self.assertAlmostEqual(cols[16], ((40.0 - 36.2) - 4.0) / .5)


class Association(unittest.TestCase):
    def test_static_and_co_moving(self):
        q, ek, ep = np.array([20.0, 0.0]), np.array([4.0, 0.0]), np.array([0.0, 0.0])
        self.assertTrue(np.allclose(L.associate(q, ek, ep, [[20.3, 0.0], [12.0, 3.0]]), [20.3, 0.0]))   # parked
        self.assertTrue(np.allclose(L.associate(q, ek, ep, [[16.2, 0.1], [30.0, 0.0]]), [16.2, 0.1]))   # follows ego
        self.assertIsNone(L.associate(q, ek, ep, [[10.0, 0.0], [20.0, 5.0]]))                            # beyond gate

    def test_merge_keeps_most_points(self):
        objs = [dict(camera='CAM_FRONT', instance=0, n=5, xy=[10.0, 0.0]),
                dict(camera='CAM_FRONT_LEFT', instance=2, n=9, xy=[10.5, 0.2]),
                dict(camera='CAM_FRONT', instance=1, n=3, xy=[20.0, 0.0])]
        self.assertEqual([(o['camera'], o['instance']) for o in L.merge(objs)],
                         [('CAM_FRONT_LEFT', 2), ('CAM_FRONT', 1)])


class Bootstrap(unittest.TestCase):
    def test_weighted_mean(self):
        v = np.array([[1.0], [1.0], [4.0]])
        scene = np.array(['a', 'a', 'b'])
        pt, lo, hi = L.scene_bootstrap(v, scene, ['a', 'b'], draws=200)
        self.assertAlmostEqual(pt[0], 2.0)
        self.assertLessEqual(lo[0], pt[0])
        self.assertGreaterEqual(hi[0], pt[0])


class Objects(unittest.TestCase):
    def test_car_objects_in_world(self):
        with tempfile.TemporaryDirectory() as td:
            root, base = make_root(td)
            objs = L.car_objects(root, base)
            self.assertEqual(list(objs), [TOKEN])
            self.assertEqual(len(objs[TOKEN]), 1)
            o = objs[TOKEN][0]
            with np.load(root / 'v57' / TOKEN / 'scan.npz') as f:
                pts = f['points'][:10] + [1.0, 0.0, 0.0]          # lidar frame -> world (pose is the mount offset)
            surface = np.median(pts[:, :2], axis=0)
            self.assertTrue(np.allclose(o['surface'], surface))
            ray = surface - [1.0, 0.0]
            self.assertTrue(np.allclose(o['xy'], surface + L.PRIOR['car'] * ray / np.linalg.norm(ray)))
            self.assertEqual(o['category'], 'car')


class Splits(unittest.TestCase):
    def test_dev_and_test_scenes(self):
        from v4.frames45 import scenes
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            used = [f'scene-{i:04}' for i in range(25)]
            tested = [f'scene-{i:04}' for i in range(25, 85)]
            sel = dict(excluded_scenes=used, samples=[dict(scene=s) for s in tested])
            (td / 'sel.json').write_text(json.dumps(sel))
            rows = [dict(scene=s, sample_token=f'{s}-{k}', lidar_us=1000 - k) for s in used + tested for k in range(3)]
            (td / 'm.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            dev = scenes('dev', td / 'm.jsonl', td / 'sel.json')
            test = scenes('test', td / 'm.jsonl', td / 'sel.json')
            self.assertEqual((len(dev), len(test)), (75, 180))
            self.assertEqual([r['lidar_us'] for r in dev[:3]], [998, 999, 1000])      # time order within a scene


if __name__ == '__main__':
    unittest.main()
