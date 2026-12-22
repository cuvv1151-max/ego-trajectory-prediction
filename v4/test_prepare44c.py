"""Unit tests for v4/prepare44c.py and v4/yolo44c.py. Synthetic data only."""
import io, json, tarfile, tempfile, unittest
from pathlib import Path
import numpy as np
from v4 import prepare44c as P
from v4 import yolo44c as Y
from v4.audit import CAMS

TOKEN = 'e' * 32


def sample():
    files = {c: f'samples/{c}/n000__{c}__1.jpg' for c in CAMS}
    files['LIDAR_TOP'] = 'samples/LIDAR_TOP/n000__LIDAR_TOP__1.pcd.bin'
    return dict(log='n000', scene='scene-x', sample_token=TOKEN, files=files)


def jpeg(w=32, h=24, shade=0):
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB', (w, h), (shade, 90, 160)).save(buf, 'JPEG')
    return buf.getvalue()


def points():
    rng = np.random.default_rng(3)
    pts = np.c_[rng.uniform(2, 30, 400), rng.uniform(-10, 10, 400), rng.uniform(-1, 2, 400)]
    return np.c_[pts, np.zeros((400, 2))].astype('<f4')


def keyframes(path, s, skip=None):
    with tarfile.open(path, 'w:gz') as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        add('samples/CAM_FRONT/other.jpg', b'unrelated')
        for i, c in enumerate(P.CHANNELS):
            if c != skip:
                add(s['files'][c], points().tobytes() if c == 'LIDAR_TOP' else jpeg(shade=i * 30))


def metadata(base, s):
    base.mkdir(parents=True, exist_ok=True)
    rows = [dict(token='l', sample_token=TOKEN, ego_pose_token='pl', calibrated_sensor_token='cl',
                 filename=s['files']['LIDAR_TOP'], width=0, height=0)]
    cal = [dict(token='cl', translation=[0.9, 0, 1.8], rotation=[1, 0, 0, 0])]
    poses = {'pl': dict(token='pl', translation=[100, 50, 0], rotation=[1, 0, 0, 0])}
    for c in CAMS:
        rows.append(dict(token='r' + c, sample_token=TOKEN, ego_pose_token='p' + c, calibrated_sensor_token='c' + c,
                         filename=s['files'][c], width=32, height=24))
        cal.append(dict(token='c' + c, translation=[1.5, 0, 1.5], rotation=[0.5, -0.5, 0.5, -0.5],
                        camera_intrinsic=[[20, 0, 16], [0, 20, 12], [0, 0, 1]]))
        poses['p' + c] = dict(token='p' + c, translation=[100.2, 50, 0], rotation=[1, 0, 0, 0])
    (base / 'meta').mkdir(exist_ok=True)
    (base / 'subset.json').write_text(json.dumps([{TOKEN: rows}, poses]))
    (base / 'meta/calibrated_sensor.json').write_text(json.dumps(cal))


class Extract(unittest.TestCase):
    def test_extract_resume_and_refuse(self):
        with tempfile.TemporaryDirectory() as td:
            td, s = Path(td), sample()
            keyframes(td / 'k.tgz', s)
            tasks = P.extract([s], td / 'k.tgz', td / 'root')
            self.assertEqual([t['camera'] for t in tasks], list(CAMS))
            self.assertTrue((td / 'root/raw/n000__LIDAR_TOP__1.pcd.bin').exists())
            self.assertFalse(any((td / 'root').rglob('*.part')))
            self.assertEqual(P.extract([s], td / 'missing.tgz', td / 'root'), tasks)   # nothing left to read
            (td / 'root/v57/pilot/tasks.json').write_text('[]')
            with self.assertRaises(ValueError):
                P.extract([s], td / 'k.tgz', td / 'root')

    def test_missing_member_stops(self):
        with tempfile.TemporaryDirectory() as td:
            td, s = Path(td), sample()
            keyframes(td / 'k.tgz', s, skip='CAM_BACK')
            with self.assertRaises(ValueError):
                P.extract([s], td / 'k.tgz', td / 'root')


class Project(unittest.TestCase):
    def test_projection_matches_v57_and_is_not_overwritten(self):
        from v4.audit import transform
        from v5.project57 import indexed
        with tempfile.TemporaryDirectory() as td:
            td, s = Path(td), sample()
            keyframes(td / 'k.tgz', s)
            P.extract([s], td / 'k.tgz', td / 'root')
            metadata(td / 'v41', s)
            P.project([s], td / 'root', td / 'v41')
            folder = td / 'root/v57' / TOKEN
            subset, poses = json.loads((td / 'v41/subset.json').read_text())
            cal = {r['token']: r for r in json.loads((td / 'v41/meta/calibrated_sensor.json').read_text())}
            world = lambda r: transform(poses[r['ego_pose_token']]) @ transform(cal[r['calibrated_sensor_token']])
            rows = {r['filename'].split('/')[1]: r for r in subset[TOKEN]}
            pts = points()[:, :3]
            with np.load(folder / 'scan.npz') as f:
                self.assertTrue(np.array_equal(f['points'], pts) and np.allclose(f['world'], world(rows['LIDAR_TOP'])))
            ids, uv, z, keep = indexed(pts, world(rows['LIDAR_TOP']), world(rows['CAM_FRONT']),
                                       np.array(cal['cCAM_FRONT']['camera_intrinsic']), (32, 24))
            with np.load(folder / 'CAM_FRONT.npz') as f:
                self.assertTrue(np.array_equal(f['ids'], ids[keep]) and np.allclose(f['z'], z[keep]))
                self.assertGreater(len(f['ids']), 0)
            P.project([s], td / 'root', td / 'v41')                    # same content: accepted
            np.savez(folder / 'CAM_BACK.npz', ids=np.array([1]), uv=np.zeros((1, 2)), z=np.ones(1), size=(32, 24))
            with self.assertRaises(ValueError):
                P.project([s], td / 'root', td / 'v41')


class Reference(unittest.TestCase):
    def test_reference_waits_for_predictions_and_filters(self):
        with tempfile.TemporaryDirectory() as td:
            td, s = Path(td), sample()
            root = td / 'root'
            root.mkdir()
            with tarfile.open(td / 'meta.tgz', 'w:gz') as tar:
                tables = dict(category=[dict(token='k1', name='vehicle.car'), dict(token='k2', name='movable_object.barrier')],
                              instance=[dict(token='i1', category_token='k1'), dict(token='i2', category_token='k2')],
                              sample_annotation=[
                                  dict(sample_token=TOKEN, instance_token='i1', translation=[1, 2, 3], rotation=[1, 0, 0, 0],
                                       size=[2, 4, 1.5], num_lidar_pts=9),
                                  dict(sample_token=TOKEN, instance_token='i2', translation=[0, 0, 0], rotation=[1, 0, 0, 0],
                                       size=[1, 1, 1], num_lidar_pts=3),
                                  dict(sample_token='f' * 32, instance_token='i1', translation=[0, 0, 0],
                                       rotation=[1, 0, 0, 0], size=[1, 1, 1], num_lidar_pts=1)])
                for name, rows in tables.items():
                    data = json.dumps(rows).encode()
                    info = tarfile.TarInfo(f'v1.0-trainval/{name}.json')
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            with self.assertRaises(ValueError):                      # predictions must come first
                P.reference([s], root, td / 'meta.tgz')
            (root / 'v44a/segment').mkdir(parents=True)
            (root / 'v44a/segment/predictions.json').write_text('{}')
            (root / 'v57').mkdir()
            P.reference([s], root, td / 'meta.tgz')
            ref = json.loads((root / 'v57/reference.json').read_text())
            self.assertEqual(list(ref), [TOKEN])
            self.assertEqual([b['category'] for b in ref[TOKEN]], ['vehicle.car'])
            self.assertEqual(ref[TOKEN][0]['count'], 9)


class _T:
    def __init__(self, a):
        self.a = np.asarray(a)

    def tolist(self):
        return self.a.tolist()

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeModel:
    task = 'segment'
    names = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

    def predict(self, path, **kw):
        assert kw == dict(save=False, verbose=False, **Y.CONFIG)
        mask = np.zeros((1, 24, 32), bool)
        mask[0, 5:10, 4:12] = True
        r = type('R', (), {})()
        r.orig_shape = (24, 32)
        r.boxes = type('B', (), dict(xyxy=_T([[4.0, 5.0, 12.0, 10.0]]), cls=_T([2.0]), conf=_T([0.8])))()
        r.masks = type('M', (), dict(data=_T(mask)))()
        return [r]


class Yolo(unittest.TestCase):
    def test_run_writes_v44a_format_refuses_overwrite_and_compares(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            kit = td / 'v57/pilot'
            (kit / 'images').mkdir(parents=True)
            tasks = []
            for i in range(2):
                img = kit / 'images' / f'{i}.jpg'
                img.write_bytes(jpeg(shade=i))
                tasks.append(dict(token=TOKEN, camera=CAMS[i], image=f'images/{i}.jpg', sha256=P.sha(img)))
            rows = Y.run(FakeModel(), tasks, kit, td / 'out', 'w.pt', 'abc', dict(ultralytics='x', torch='y'))
            data = json.loads((td / 'out/segment/predictions.json').read_text())
            self.assertEqual((data['task'], data['sha256'], data['config']), ('segment', 'abc', Y.CONFIG))
            self.assertEqual(rows[0]['boxes'][0]['category'], 'car')
            with np.load(td / 'out/segment/000.npz') as f:
                self.assertEqual(f['masks'].shape, (1, 24, 32))
            with self.assertRaises(ValueError):
                Y.run(FakeModel(), tasks, kit, td / 'out', 'w.pt', 'abc', {})
            Y.run(FakeModel(), tasks, kit, td / 'again', 'w.pt', 'abc', {})
            cmp = Y.compare(td / 'again/segment', td / 'out/segment')
            self.assertEqual((cmp['same_counts'], cmp['same_categories'], cmp['max_box_px'], cmp['min_mask_iou']),
                             (True, True, 0.0, 1.0))


if __name__ == '__main__':
    unittest.main()
