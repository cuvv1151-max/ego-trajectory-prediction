"""The PC side of V6 on a made-up nuScenes: archive, positions, thresholds, decisions. Needs no weights and no data."""
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from v4.audit import CAMS, LIDAR
from v6 import detect, score

W, H, K = 320, 180, [[250., 0, 160], [0, 250., 90], [0, 0, 1]]
TURN = dict(CAM_FRONT=0, CAM_FRONT_LEFT=55, CAM_FRONT_RIGHT=-55, CAM_BACK=180, CAM_BACK_LEFT=110, CAM_BACK_RIGHT=-110)
FRAMES = 6
# rear face in the world: x, y of its middle; the last one is a wall that nobody annotated
THINGS = dict(ahead=(120., 200.), left=(112., 215.), wall=(118., 194.))
SCORES = dict(A=dict(ahead=.5, left=.15), B=dict(ahead=.9, left=.8, wall=.12), C=dict(ahead=.7, left=.4))


def quaternion(rotation):
    x, y, z, w = rotation.as_quat()
    return [w, x, y, z]


def mount(channel):
    if channel == LIDAR:
        return Rotation.identity(), np.array([1., 0, 1.8])
    forward = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    return Rotation.from_euler('z', TURN[channel], degrees=True)*forward, np.array([1.5, 0, 1.5])


def face(thing, n):
    """Points on the rear face, 1.8 m wide and 1.5 m high, seen from behind."""
    x, y = THINGS[thing]
    across, up = np.meshgrid(np.linspace(-.9, .9, n), np.linspace(.05, 1.5, n))
    return np.stack([np.full(across.size, x), y + across.ravel(), up.ravel()], 1)


def corners(thing, ego, channel):
    """The image box around the rear face, or None outside the image."""
    rotation, place = mount(channel)
    local = rotation.inv().apply(face(thing, 2) - ego - place)
    if (local[:, 2] < 1).any():
        return None
    uv = (local/local[:, 2:]) @ np.array(K)[:2].T
    x1, y1, x2, y2 = *uv.min(0), *uv.max(0)
    return [x1, y1, x2, y2] if x1 >= 0 and y1 >= 0 and x2 < W and y2 < H else None


def nuscenes(folder):
    """Tables and keyframes of three night scenes; the first shares its log with the development scenes."""
    tables = {n: [] for n in ('scene', 'log', 'sample', 'sample_data', 'ego_pose', 'calibrated_sensor', 'sensor',
                              'category', 'instance', 'sample_annotation')}
    files, boxes = {}, {}
    for c in [*CAMS, LIDAR]:
        rotation, place = mount(c)
        tables['sensor'].append(dict(token=f'sensor {c}', channel=c))
        tables['calibrated_sensor'].append(dict(token=f'cal {c}', sensor_token=f'sensor {c}',
                                                rotation=quaternion(rotation), translation=list(place),
                                                camera_intrinsic=[] if c == LIDAR else K))
    tables['category'] = [dict(token='cat', name='vehicle.car')]
    tables['instance'] = [dict(token=t, category_token='cat') for t in ('ahead', 'left')]
    image = io.BytesIO()
    Image.new('RGB', (W, H), (40, 40, 40)).save(image, 'JPEG')
    for k, log in enumerate(('used-2018-11-14', 'other-2018-11-14', 'new-2018-11-21')):
        tables['scene'].append(dict(token=f's{k}', name=f'scene-{k}', nbr_samples=FRAMES, description='Night, cars'))
        for i in range(FRAMES):
            token, stamp, ego = f'{k}-{i}', 1_000_000*(100*k + 1) + 500_000*i, np.array([100. + i, 200, 0])
            tables['sample'].append(dict(token=token, timestamp=stamp, scene_token=f's{k}'))
            for c in [*CAMS, LIDAR]:
                name = f'samples/{c}/{log}__{c}__{stamp}.' + ('pcd.bin' if c == LIDAR else 'jpg')
                key = f'{token} {c}'
                tables['ego_pose'].append(dict(token=key, timestamp=stamp, rotation=[1, 0, 0, 0],
                                               translation=list(ego)))
                tables['sample_data'].append(dict(token=key, sample_token=token, ego_pose_token=key, timestamp=stamp,
                                                  calibrated_sensor_token=f'cal {c}', is_key_frame=True, height=H,
                                                  width=W, filename=name))
                boxes[Path(name).name] = {t: corners(t, ego, c) for t in THINGS} if c != LIDAR else None
                files[name] = image.getvalue()
            scan = np.concatenate([face(t, 12) for t in THINGS]) - ego - mount(LIDAR)[1]
            scan = np.pad(scan, ((0, 0), (0, 2))).astype('<f4')
            files[f'samples/{LIDAR}/{log}__{LIDAR}__{stamp}.pcd.bin'] = scan.tobytes()
            for t in ('ahead', 'left'):
                x, y = THINGS[t]
                tables['sample_annotation'].append(dict(
                    token=f'{token} {t}', sample_token=token, instance_token=t, translation=[x + 2, y, .8],
                    size=[1.8, 4, 1.5], rotation=[1, 0, 0, 0], num_lidar_pts=144))
    with tarfile.open(folder/'meta.tgz', 'w:gz') as tar:
        for n, rows in tables.items():
            add(tar, f'v1.0-trainval/{n}.json', json.dumps(rows).encode())
    with tarfile.open(folder/'keyframes.tgz', 'w:gz') as tar:
        for name, data in files.items():
            add(tar, name, data)
    return boxes


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


class Boxes:
    def __init__(self, rows):
        self.xyxy, self.cls, self.conf = (np.array([r[k] for r in rows], float) for k in range(3))
        self.n = len(rows)

    def __len__(self):
        return self.n


def enter(test):
    """An empty working folder for one test."""
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)
    test.addCleanup(os.chdir, os.getcwd())
    os.chdir(folder.name)


class Chain(unittest.TestCase):
    """Everything from the archive to the decisions, with a detector that is told what to see."""

    def setUp(self):
        enter(self)
        self.boxes = nuscenes(Path())
        for f in ('results', 'artifacts/v41', 'artifacts/v44a', 'artifacts/v45', 'artifacts/v58/base',
                  'artifacts/v6/weights'):
            Path(f).mkdir(parents=True)
        used = json.dumps(dict(scene='x', files=dict(CAM_FRONT='samples/CAM_FRONT/used-2018-11-14__CAM_FRONT__1.jpg')))
        for f in ('artifacts/v41/manifest.jsonl', 'artifacts/v58/base/manifest.jsonl'):
            Path(f).write_text(used + '\n')
        for w, *_ in detect.ARMS.values():
            w.write_bytes(str(w).encode())
        base, root, _ = detect.SETS['part10']
        both = 'part05', 'part10'
        for patch in (mock.patch.dict(detect.SETS, part05=('artifacts/day', root, 'artifacts/day/annotations.json')),
                      mock.patch.dict(detect.SPLITS, dev=both, test=both),
                      mock.patch.dict(detect.SIZES, part10=(2, 2*FRAMES)),
                      mock.patch.dict(detect.ARCHIVES, part10=Path('keyframes.tgz')),
                      mock.patch.object(detect, 'META', Path('meta.tgz')),
                      mock.patch.object(detect, 'detect', self.see)):
            patch.start()
            self.addCleanup(patch.stop)
        detect._frames.clear()
        detect.night()
        last = next(Path(root).glob('v57/*/CAM_FRONT.npz'))      # as if stopped while writing this file
        last.write_bytes(b'cut short')
        Path(root, 'done.txt').unlink()
        detect.night()
        with np.load(last) as f:
            self.assertIn('uv', f)
        shutil.copytree(base, 'artifacts/day')      # the same drives once more, called day
        for f, old, new in (('manifest.jsonl', 'scene-', 'day-'), ('meta/scene.json', 'scene-', 'day-'),
                            ('meta/scene.json', 'Night', 'Sunny')):
            f = Path('artifacts/day')/f
            f.write_text(f.read_text().replace(old, new))

    def see(self, arm, image):
        classes = {v: k for k, v in detect.ARMS[arm][2].items()}
        here = self.boxes[image.name]
        rows = sorted(((here[t], classes['car'], s) for t, s in SCORES[arm[0]].items() if here[t]), key=lambda r: -r[2])
        result = mock.Mock(boxes=Boxes(rows))
        masks = np.zeros((len(rows), H, W))
        for mask, ((x1, y1, x2, y2), _, _) in zip(masks, rows):
            mask[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = 1
        result.masks.data = mock.Mock(**{'cpu.return_value.numpy.return_value': masks})
        return result

    def test_archive_to_decisions(self):
        chosen = json.loads(Path('artifacts/v6/base/selection.json').read_bytes())
        self.assertEqual(chosen['test_scenes'], ['scene-1', 'scene-2'])      # scene-0 shares a log
        for arm in detect.ARMS:
            for name in ('part05', 'part10'):
                for scene, tasks in detect.views(name).items():
                    self.assertEqual(len(tasks), 3*FRAMES)
                    detect.one(arm, name, scene, tasks)
        self.old_chain()
        with mock.patch.object(score, 'THRESHOLDS', (.1, .15, .2, .25)):
            score.dev()
            frozen = json.loads(score.FREEZE.read_bytes())
            self.assertEqual(frozen['same_as_before'], dict(keyframes=4*FRAMES, different=0))
            self.assertEqual(frozen['chosen']['B'], dict(threshold=.15, margin=0., rule_met=True))   # .10 adds the wall
            self.assertEqual(frozen['chosen']['C'], dict(threshold=.1, margin=0., rule_met=True))
            score.dev()                                                      # thresholds are chosen once
            self.assertEqual(json.loads(score.FREEZE.read_bytes()), frozen)
            self.windows()
            score.test()
        out = json.loads(Path('results/v6_test.json').read_bytes())
        for light in ('day', 'night'):
            self.assertEqual(out[light]['A']['recall']['value'], .5)
            self.assertEqual(out[light]['A']['box'], .5)
            self.assertEqual(out[light]['A']['missed_without_box'], 1)
            for arm in ('B17', 'B37', 'B73', 'C'):
                self.assertEqual((out[light][arm]['recall']['value'], out[light][arm]['precision']['value']), (1, 1))
            self.assertEqual(out[light]['B']['recall'], dict(value=1, low=1, high=1))
        self.assertEqual(out['decisions']['N'] | dict(limit=0), dict(
            light='night', measure='recall', limit=0, value=.5, low=.5, high=.5, holds=True))
        self.assertTrue(all(d['holds'] for d in out['decisions'].values()))
        self.assertIn('may replace', out['conclusion'])
        self.assertIn('higher resolution', out['conclusion'])
        self.assertEqual(out['other_evening']['scenes'], 1)
        self.assertEqual(out['lead_night']['B17'], dict(windows=4, gt_lead=4, perceived=4, matched=4, f1=1.))
        self.assertEqual(len(Path('results/v6_scenes.csv').read_text().splitlines()), 1 + 5*4)
        self.assertEqual(len(Path('results/v6_curve.csv').read_text().splitlines()), 1 + 5*4*2)
        detect.ARMS['B37'][0].write_bytes(b'another model')
        with self.assertRaises(SystemExit) as e:
            score.verify()
        self.assertIn('B37', str(e.exception))

    def old_chain(self):
        """What V4.5 makes of the same detections above 0.25, stored where v6/score.py looks for it."""
        from v4 import lead45
        base, root = Path(detect.SETS['part10'][0]), Path(detect.SETS['part10'][1])
        tasks, rows = json.loads((root/'v57/pilot/tasks.json').read_bytes()), []
        folder = root/'v44a/segment'
        folder.mkdir(parents=True)
        for i, t in enumerate(tasks):
            r = self.see('A', Path(t['image']))
            keep = [j for j, s in enumerate(r.boxes.conf.tolist()) if s > .25]
            rows.append(dict(task=t, size=[W, H], boxes=[
                dict(category='car', score=r.boxes.conf.tolist()[j], xyxy=r.boxes.xyxy.tolist()[j]) for j in keep]))
            if keep:
                np.savez(folder/f'{i:03}.npz', masks=r.masks.data.cpu().numpy().astype(bool)[keep])
        (folder/'predictions.json').write_text(json.dumps(dict(task='segment', sha256=lead45.WEIGHT, rows=rows)))
        cars = lead45.car_objects(root, base)
        self.assertEqual(sum(map(len, cars.values())), 2*FRAMES)
        (root/'objects_vehicles.json').write_text(json.dumps(cars))

    def windows(self):
        """Forecaster windows whose annotated lead is the vehicle ahead."""
        rows = [(f'scene-{k}', f'{k}-{i}', 122. - 100 - i) for k in (1, 2) for i in (4, 5)]
        X = np.zeros((len(rows), 21))
        X[:, 11], X[:, 12], X[:, 13] = .5, 1, [r[2] for r in rows]
        np.savez('artifacts/v45/windows.npz', X=X, names=[r[0] for r in rows], T=[r[1] for r in rows])


class Rules(unittest.TestCase):
    def rows(self, **precision):
        """Development rows with 1,000 reported vehicles each; precision per arm: by day and at night, per threshold."""
        out = [dict(arm='A', threshold=.25, light=light, tp=tp, fp=1000 - tp)
               for light, tp in (('day', 800), ('night', 600))]
        for arm, values in precision.items():
            for t, pair in zip(score.THRESHOLDS, values):
                out += [dict(arm=arm, threshold=t, light=light, tp=tp, fp=1000 - tp)
                        for light, tp in zip(('day', 'night'), pair)]
        return out

    def test_lowest_threshold_that_is_good_by_day_and_at_night(self):
        values = [(700, 650), (810, 590), (820, 600), (900, 900)] + [(950, 950)]*7
        self.assertEqual(score.choose(self.rows(C=values), ('C',)), dict(threshold=.2, margin=0., rule_met=True))

    def test_seeds_share_the_threshold_of_their_mean(self):
        values = [(790, 700)]*3 + [(810, 700)]*8, [(815, 700)]*11
        self.assertEqual(score.choose(self.rows(B17=values[0], B37=values[1]), ('B17', 'B37'))['threshold'], .1)
        self.assertEqual(score.choose(self.rows(B17=values[0]), ('B17',))['threshold'], .25)

    def test_nearest_threshold_when_none_is_good_enough(self):
        values = [(700, 500)]*5 + [(790, 595)] + [(799, 550)]*5
        self.assertEqual(score.choose(self.rows(C=values), ('C',)), dict(threshold=.35, margin=-.01, rule_met=False))

    def test_thresholds_are_those_of_the_plan(self):
        self.assertEqual(score.THRESHOLDS, (.1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6))

    def test_interval_resamples_scenes_and_averages_seeds(self):
        random = np.random.default_rng(1)
        scenes = [f's{k}' for k in range(9)]
        draw = lambda: {s: dict(gt=int(g), tp=int(random.integers(0, g + 1)), fp=int(random.integers(0, 9)))
                        for s, g in zip(scenes, random.integers(1, 30, 9))}
        counts = {a: draw() for a in ('A', 'B17', 'B37')}
        for a in ('B17', 'B37'):
            for s in scenes:
                counts[a][s]['gt'] = counts['A'][s]['gt']
                counts[a][s]['tp'] = min(counts[a][s]['tp'], counts['A'][s]['gt'])
        got = score.interval(counts, ('B17', 'B37'), ('A',), scenes, 'precision', draws=400)
        pick = np.random.default_rng(score.SEED).integers(0, 9, (400, 9))

        def rate(arm, chosen):
            tp, fp = (sum(counts[arm][scenes[i]][k] for i in chosen) for k in ('tp', 'fp'))
            return tp/max(tp + fp, 1)
        by_hand = [(rate('B17', p) + rate('B37', p))/2 - rate('A', p) for p in pick]
        self.assertAlmostEqual(got['low'], np.percentile(by_hand, 2.5), 5)
        self.assertAlmostEqual(got['high'], np.percentile(by_hand, 97.5), 5)
        self.assertAlmostEqual(got['value'], (rate('B17', range(9)) + rate('B37', range(9)))/2 - rate('A', range(9)), 5)

    def test_wording_follows_the_rules(self):
        held = lambda **no: {k: dict(holds=not no.get(k)) for k in score.RULES}
        far, near = dict(B=.6, C=.4), dict(B=.6, C=.575)
        self.assertIn('may replace', score.conclusion(held(), far))
        self.assertIn('at a cost', score.conclusion(held(G3=True), far))
        self.assertIn('No evidence', score.conclusion(held(N=True), far))
        self.assertNotIn('resolution', score.conclusion(held(), far))
        self.assertIn('resolution', score.conclusion(held(), near))


class Archive(unittest.TestCase):
    def test_models_are_checked_against_the_manifest(self):
        enter(self)
        Path('results').mkdir()
        files = {f'{n}.json': b'{}' for n in ('prepare', 'timing', 'report')}
        for s in detect.SEEDS:
            files.update({f'seed{s}/weights/best.pt': f'model {s}'.encode(), f'seed{s}/results.csv': b'epoch\n',
                          f'seed{s}/args.yaml': b'epochs: 30\n', f'seed{s}/done.json': b'{}'})
        manifest = json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
        for name in ('good.zip', 'bad.zip'):
            with zipfile.ZipFile(name, 'w') as z:
                z.writestr('manifest.json', manifest)
                for k, v in files.items():
                    z.writestr(k, v + b'!'*(name == 'bad.zip' and k == 'seed37/weights/best.pt'))
        with self.assertRaises(SystemExit) as e:
            detect.main('weights', 'bad.zip')
        self.assertIn('seed37', str(e.exception))
        self.assertFalse(detect.ARMS['B17'][0].exists())
        detect.main('weights', 'good.zip')
        self.assertEqual(detect.ARMS['B73'][0].read_bytes(), b'model 73')
        self.assertTrue(Path('results/v6_training_17.csv').exists())


if __name__ == '__main__':
    unittest.main()
