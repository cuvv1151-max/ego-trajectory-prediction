"""Export a full-resolution local PLY and a self-contained interactive preview."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from v5.odometry import DEFAULT


def export(root):
    with np.load(root/'odometry.npz') as data:
        xyz = data['points']
        times = data['times']
        estimated = data['poses'][:,:3,3]
    table = np.loadtxt(root/'trajectory.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(table[:,1:4],estimated,atol=1e-6)
    np.testing.assert_allclose(table[:,0],(times-times[0])/1e6,atol=1e-6)
    if not np.isfinite(xyz).all():
        raise ValueError('Invalid map coordinates')
    with (root/'map.ply').open('wb') as f:
        header = ('ply\nformat binary_little_endian 1.0\ncomment first ego frame in meters\n'
                  f'element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        f.write(header.encode('ascii'))
        xyz.astype('<f4').tofile(f)
    rng = np.random.default_rng(51)
    sample = xyz[rng.choice(len(xyz),min(len(xyz),160000),replace=False)]
    payload = dict(scene=root.name, total=len(xyz), frames=table[:,:8].tolist(),
                   cloud=base64.b64encode(sample.astype('<f4').tobytes()).decode('ascii'))
    template = Path(__file__).with_name('map.html').read_text(encoding='utf-8-sig')
    text = json.dumps(payload,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (root/'map.html').write_text(template.replace('/*DATA*/null',text),encoding='utf8')
    print(len(xyz),'PLY points,',len(sample),'preview points')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT)
    export(parser.parse_args().root)
