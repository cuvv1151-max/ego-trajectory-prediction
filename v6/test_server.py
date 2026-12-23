"""python -m unittest discover -s v6 -t ."""
import base64
import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np

from v6 import server

READY = all(importlib.util.find_spec(name) for name in ('ultralytics', 'pycocotools', 'cv2'))


def when(text):
    return int(datetime.fromisoformat(text).timestamp()*1e6)


class Rules(unittest.TestCase):
    def test_sun(self):
        singapore, boston = server.PLACES['singapore'], server.PLACES['boston']
        # Singapore, 14 November 2018: sunset at 18:50. The nuScenes night scenes begin at 18:57.
        self.assertAlmostEqual(server.sun(when('2018-11-14T18:50:00+08:00'), *singapore), -.8, delta=.4)
        self.assertLess(server.sun(when('2018-11-14T18:57:54+08:00'), *singapore), 0)
        self.assertGreater(server.sun(when('2018-10-08T16:03:24+08:00'), *singapore), 20)
        # Boston, 28 August 2018: noon near 12:45 daylight time, 57 degrees high; sunset at 19:26.
        self.assertAlmostEqual(server.sun(when('2018-08-28T12:45:00-04:00'), *boston), 57.3, delta=.5)
        self.assertAlmostEqual(server.sun(when('2018-08-28T19:26:00-04:00'), *boston), -.8, delta=.5)

    def test_cities(self):
        name = 'n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800367912460.jpg'
        self.assertEqual(server.city('singapore-onenorth', name), ('singapore', server.PLACES['singapore']))
        self.assertEqual(server.city('elsewhere', name.replace('+0800', '-0500')), ('other', (40., -75)))
        self.assertEqual(server.city('elsewhere', 'image.jpg'), ('other', (40., 0.)))

    def test_night_images_make_up_a_third(self):
        day, night = [f'd{i}' for i in range(1000)], [f'n{i}' for i in range(70)]
        rows = server.repeats(day, night)
        self.assertEqual(sum(r[0] == 'd' for r in rows), 1000)
        self.assertEqual(sum(r[0] == 'n' for r in rows), 500)
        times = [rows.count(n) for n in night]
        self.assertEqual((min(times), max(times)), (7, 8))
        self.assertEqual(server.repeats(day[:10], night), sorted(day[:10] + night))  # already more than a third
        self.assertEqual(server.repeats(day, []), sorted(day))

    def test_classes(self):
        self.assertEqual(len(server.NAMES), 10)
        self.assertEqual(set(server.CLASS.values()), set(range(10)))
        self.assertEqual([server.NAMES[c] for c in server.VEHICLES], ['car', 'truck', 'bus'])

    def test_wait_gives_up_on_a_stalled_download(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(server.time, 'sleep'):
            file = Path(tmp)/'a.tgz'
            file.write_bytes(b'123')
            server.wait(file, 3)
            with self.assertRaisesRegex(SystemExit, 'stopped at 3 of 5'):
                server.wait(file, 5, patience=-1)


def fake(work, n=60, size=(900, 1600)):
    """A small nuImages: tables and images in the layout of the real archives. Returns the masks by image name."""
    import cv2
    from pycocotools import mask as coco
    rng, h, w = np.random.default_rng(0), *size
    logs = [('n015-2018-07-24-11-22-45+0800', 'singapore-onenorth'), ('n015-2018-07-25-20-10-00+0800', 'singapore-q'),
            ('n015-2018-11-21-19-38-26+0800', 'singapore-onenorth'), ('n008-2018-05-21-11-06-59-0400', 'boston-sea')]
    kinds = ['vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid', 'human.pedestrian.adult', 'animal']
    masks, files, meta = {}, {}, {}
    for split in ('train', 'val'):
        t = dict(category=[dict(token=f'c{i}', name=k) for i, k in enumerate(kinds)],
                 log=[dict(token=f'l{i}', logfile=x, date_captured=x[5:15], location=y)
                      for i, (x, y) in enumerate(logs)],
                 sample=[], sample_data=[], object_ann=[])
        for i in range(n):
            j = i % len(logs)
            start = datetime.strptime(logs[j][0].split('-', 1)[1], '%Y-%m-%d-%H-%M-%S%z')
            us = int(start.timestamp()*1e6) + i*1000 + (500 if split == 'val' else 0)
            name = f'samples/CAM_FRONT/{logs[j][0]}__CAM_FRONT__{us}.jpg'
            t['sample'].append(dict(token=f's{i}', timestamp=us, log_token=f'l{j}', key_camera_token=f'k{i}'))
            for key in (True, False):
                t['sample_data'].append(dict(token=f'k{i}' if key else f'x{i}', sample_token=f's{i}', timestamp=us,
                                             filename=name if key else name.replace('samples', 'sweeps'),
                                             is_key_frame=key, width=w, height=h))
            image = rng.integers(0, 60, (h, w, 3), np.uint8)
            masks[Path(name).name] = []
            for k in range(1 + i % 4):
                c, x, y = int(rng.integers(0, 5)), int(rng.integers(100, w - 500)), int(rng.integers(100, h - 400))
                m = np.zeros((h, w), np.uint8)
                cv2.ellipse(m, (x + 150, y + 100), (150, 90), 0, 0, 360, 1, -1)
                m[:, x + 130:x + 150] = 0  # a post in front: two parts
                image[m > 0] = np.array([40, 90, 200]) + 10*c
                counts = base64.b64encode(coco.encode(np.asfortranarray(m))['counts']).decode()
                t['object_ann'].append(dict(token=f'o{i}-{k}', sample_data_token=f'k{i}', category_token=f'c{c}',
                                            bbox=[x, y + 10, x + 300, y + 190],
                                            mask=None if i == 0 else dict(size=[h, w], counts=counts)))
                if c < 4:
                    masks[Path(name).name].append((server.CLASS[kinds[c]], m))
            files[name] = cv2.imencode('.jpg', image)[1].tobytes()
        meta.update({f'v1.0-{split}/{k}.json': json.dumps(v).encode() for k, v in t.items()})
    for archive, members in (('metadata', meta), ('samples', files)):
        with tarfile.open(work/f'nuimages-v1.0-all-{archive}.tgz', 'w:gz') as tar:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return masks


@unittest.skipUnless(READY, 'needs ultralytics and pycocotools')
class Set(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.masks = fake(cls.work)
        sizes = {name: (cls.work/name).stat().st_size for name in server.ARCHIVES}
        with mock.patch.object(server, 'cores', return_value=2), mock.patch.object(server, 'ARCHIVES', sizes):
            server.prepare(cls.work)
        cls.record = json.loads((cls.work/'set/prepare.json').read_text())

    def test_counts(self):
        for split in ('train', 'val'):
            r = self.record['splits'][split]
            self.assertEqual((r['images'], r['night'], r['skipped_images']), (45, 15, 15))
            self.assertEqual(r['skipped_days'], ['singapore 2018-11-21'])
            self.assertEqual((r['places']['singapore'], r['places']['boston']), (30, 15))
        self.assertEqual(self.record['lists'],
                         dict(train=45, val=45, val_day=30, val_night=15, time_train=5, time_val=5))

    def test_no_image_of_a_skipped_day(self):
        names = [p.name for p in (self.work/'set/images').rglob('*.jpg')]
        self.assertEqual(len(names), 90)
        self.assertFalse(any('2018-11-21' in n for n in names))

    def test_labels_draw_the_masks_again(self):
        import cv2
        for file in (self.work/'set/labels').rglob('*.txt'):
            truth = self.masks[file.stem + '.jpg']
            lines = [line.split() for line in file.read_text().splitlines()]
            self.assertEqual([int(r[0]) for r in lines], [c for c, _ in truth])
            image = cv2.imread(str(self.work/'set/images'/file.parent.name/(file.stem + '.jpg')))
            self.assertEqual(image.shape, (360, 640, 3))
            for row, (_, m) in zip(lines, truth):
                polygon = np.array(row[1:], float).reshape(-1, 2)*[1600, 900]
                self.assertTrue((polygon >= 0).all())
                drawn = cv2.fillPoly(np.zeros((900, 1600), np.uint8), [np.round(polygon).astype(np.int32)], 1)
                overlap = (drawn & m).sum()/max((drawn | m).sum(), 1)
                self.assertGreater(overlap, .6 if len(polygon) == 4 else .97)

    def test_coco_numbers_for_the_vehicles(self):
        weights = mock.Mock(names={i: str(i) for i in range(80)})
        with mock.patch('ultralytics.YOLO', return_value=weights):
            server.coco_labels(self.work)
        for file in (self.work/'set/labels/val').glob('*.txt'):
            here = [int(r.split()[0]) for r in file.read_text().splitlines()]
            there = [int(r.split()[0]) for r in (self.work/'set/coco/labels/val'/file.name).read_text().splitlines()]
            self.assertEqual(there, [server.VEHICLES[c] for c in here if c in server.VEHICLES])
        self.assertEqual(len((self.work/'set/coco/val_night.txt').read_text().splitlines()), 15)


if __name__ == '__main__':
    unittest.main()
