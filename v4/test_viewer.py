"""Check all rendered projections against the V4.1 world-coordinate path."""
import json
import unittest
from pathlib import Path
import numpy as np
from v4.audit import CAMS, LIDAR, transform, project
from v4.viewer import choose, pixels


class Projection(unittest.TestCase):
    def test_index_preserved(self):
        xyz = np.array([[0,0,-1],[1,2,4],[4,0,1],[2,1,3]])
        np.testing.assert_array_equal(pixels(xyz,np.eye(4),np.eye(3),(1,1))[:,0],[1,3])

    @unittest.skipUnless(Path('artifacts/v42/v42.html').exists(), 'local V4.2 data required')
    def test_local(self):
        root = Path('artifacts/v41')
        out = Path('artifacts/v42')
        data=json.loads((out/'v42.html').read_text(encoding='utf8').split('const data=')[1].split(';\nconst $')[0])
        rows=choose(root,data['scene'],len(data['frames']))
        subset,poses=json.loads((root/'subset.json').read_text())
        cal={r['token']:r for r in json.loads((root/'meta/calibrated_sensor.json').read_text())}
        for row,f in zip(rows,data['frames']):
            self.assertEqual(f['token'],row['sample_token'])
            records={r['filename']:r for r in subset[f['token']]}
            def world(channel):
                r=records[row['files'][channel]]
                cs=cal[r['calibrated_sensor_token']]
                return transform(poses[r['ego_pose_token']]) @ transform(cs), cs
            pts=np.fromfile(out/'cache'/Path(row['files'][LIDAR]).name,'<f4').reshape(-1,5)[:,:3]
            lidar,cs=world(LIDAR)
            mat=transform(cs)
            np.testing.assert_allclose(pts@mat[:3,:3].T+mat[:3,3],np.array(f['xyz'])/100,atol=.005001)
            self.assertEqual(len(f['views']),6)
            for channel,v in zip(CAMS,f['views']):
                cam,cs=world(channel)
                uv,_=project(pts,lidar,cam,np.array(cs['camera_intrinsic']),(v['w'],v['h']))
                np.testing.assert_array_equal(np.floor(uv),np.array(v['uv'])[:,1:])
