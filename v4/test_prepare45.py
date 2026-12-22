"""Unit tests for v4/prepare45.py with a synthetic metadata archive. Run: python -m unittest discover -s v4"""
import io, json, tarfile, tempfile, unittest
from pathlib import Path
import numpy as np
from v4 import prepare45 as P


def tables(n=12):
    samples = [dict(token=f's{i:02}', scene_token='sc1', timestamp=1_000_000 + 500_000 * i) for i in range(n)]
    lidar = [dict(token=f'd{i:02}', sample_token=f's{i:02}', ego_pose_token=f'p{i:02}', is_key_frame=True,
                  filename=f'samples/LIDAR_TOP/x__LIDAR_TOP__{i}.pcd.bin', timestamp=1_000_000 + 500_000 * i)
             for i in range(n)]
    cam = [dict(token='c0', sample_token='s00', ego_pose_token='q0', is_key_frame=True,
                filename='samples/CAM_FRONT/x.jpg', timestamp=1_000_000)]
    poses = [dict(token=f'p{i:02}', translation=[1.0 * i, 0.0, 0.0], rotation=[1.0, 0, 0, 0]) for i in range(n)]
    ann = []
    for i in range(n):
        ann.append(dict(token=f'a{i}', sample_token=f's{i:02}', instance_token='car', translation=[10.0 + 1.2 * i, 0.3, 1],
                        size=[1.9, 4.5, 1.6], rotation=[1.0, 0, 0, 0], num_lidar_pts=50))
        ann.append(dict(token=f'b{i}', sample_token=f's{i:02}', instance_token='ped', translation=[5.0, 6.0, 1],
                        size=[.6, .6, 1.7], rotation=[1.0, 0, 0, 0], num_lidar_pts=9))
        ann.append(dict(token=f'c{i}', sample_token=f's{i:02}', instance_token='cone', translation=[3.0, 1.0, 0],
                        size=[.3, .3, .7], rotation=[1.0, 0, 0, 0], num_lidar_pts=4))
    return dict(scene=[dict(token='sc1', name='scene-0001', log_token='l1', nbr_samples=n)],
                log=[dict(token='l1', logfile='log-A', location='boston-seaport')],
                sample=samples, sample_data=lidar + cam, ego_pose=poses + [dict(token='q0', translation=[0, 0, 0],
                                                                               rotation=[1.0, 0, 0, 0])],
                category=[dict(token='k1', name='vehicle.car'), dict(token='k2', name='human.pedestrian.adult'),
                          dict(token='k3', name='movable_object.trafficcone')],
                instance=[dict(token='car', category_token='k1'), dict(token='ped', category_token='k2'),
                          dict(token='cone', category_token='k3')],
                sample_annotation=ann, map=[])


def archive(path, data):
    with tarfile.open(path, 'w:gz') as tar:
        for name, rows in data.items():
            raw = json.dumps(rows, indent=1).encode()
            info = tarfile.TarInfo(f'v1.0-trainval/{name}.json')
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))


class Prepare(unittest.TestCase):
    def test_extract_scenes_annotations_windows(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            archive(td / 'meta.tgz', tables())
            (td / 'x').mkdir()
            P.extract(td / 'meta.tgz', td / 'x')
            self.assertEqual(sorted(p.stem for p in (td / 'x').iterdir()), sorted(P.TABLES))
            self.assertEqual(P.scenes(td / 'x'), {'sc1': dict(name='scene-0001', log='log-A',
                                                              location='boston-seaport', samples=12)})
            ann = P.part08(td / 'x', ['s04', 's05'])
            self.assertEqual(sorted(ann), ['s04', 's05'])
            self.assertEqual([a['instance'] for a in ann['s04']['annotations']], ['car', 'ped'])   # no cone
            data = P.windows(td / 'x', counts=None)
            self.assertEqual(list(data['T']), ['s04', 's05'])                  # i in range(4, n - 6)
            self.assertTrue(np.all(data['X'][:, 12] == 1))                     # the car is the lead candidate
            self.assertAlmostEqual(data['X'][0, 13], 10.0 + 1.2 * 4 - 4.0)     # ego-frame forward offset
            self.assertEqual(list(data['lead']), ['car', 'car'])
            self.assertEqual(len(data['val']), 2)

    def test_missing_table_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            t = tables()
            del t['ego_pose']
            archive(td / 'meta.tgz', t)
            (td / 'x').mkdir()
            with self.assertRaises(ValueError):
                P.extract(td / 'meta.tgz', td / 'x')

    def test_split_matches_train_script(self):
        S = np.array([f'scene{i % 10}' for i in range(40)])
        val = P.split(S)
        self.assertEqual(len(set(S[val])), 2)                                 # a fifth of 10 scenes
        self.assertTrue(all((S == s).sum() == (S[val] == s).sum() for s in set(S[val])))


if __name__ == '__main__':
    unittest.main()
