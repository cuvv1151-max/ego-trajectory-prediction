"""Check the pilot outputs and save diagnostic counts without changing estimates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from v5.odometry import DEFAULT


def verify(root):
    manifest = json.loads((root/'input.json').read_text())
    with np.load(root/'odometry.npz') as data:
        poses,times,stats,points = (data[k] for k in ('poses','times','stats','points'))
    if not np.array_equal(times,manifest['times']) or len(set(manifest['names']))!=len(times):
        raise ValueError('Incomplete input coverage')
    if not all(np.isfinite(v).all() for v in (poses,stats,points)):
        raise ValueError('Non-finite estimates')
    R=poses[:,:3,:3]
    np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-8)
    np.testing.assert_allclose(R.transpose(0,2,1)@R,np.broadcast_to(np.eye(3),R.shape),atol=1e-8)
    np.testing.assert_allclose(poses[0],np.eye(4))
    with (root/'map.ply').open('rb') as f:
        header=f.read(1024).split(b'end_header\n')[0]
        if f'element vertex {len(points)}\n'.encode() not in header:
            raise ValueError('Unexpected vertex count')
        f.seek(len(header)+len(b'end_header\n'))
        np.testing.assert_array_equal(np.fromfile(f,'<f4').reshape(-1,3),points.astype('<f4'))
    fingerprint=hashlib.sha256()
    total=0
    for name in manifest['names']:
        raw=(root/'scans'/name).read_bytes()
        cloud=np.frombuffer(raw,dtype='<f4').reshape(-1,5)
        if not len(cloud) or not np.isfinite(cloud[:,:3]).all():
            raise ValueError(name)
        fingerprint.update(name.encode())
        fingerprint.update(hashlib.sha256(raw).digest())
        total+=len(cloud)
    table=np.loadtxt(root/'trajectory.csv',delimiter=',',skiprows=1)
    err=np.linalg.norm(table[:,1:4]-table[:,4:7],axis=1)
    np.testing.assert_allclose(table[:,7],err,atol=3e-7)
    summary=json.loads((root/'metrics.json').read_text())
    np.testing.assert_allclose(np.sqrt(np.mean(err**2)),summary['ate_rmse_m'],atol=3e-7)
    dt=np.diff(times)/1000
    report=dict(scene=manifest['scene'],scans=len(times),keyframes=sum(manifest['keyframes']),
        input_points=total,ordered_scans_sha256=fingerprint.hexdigest(),
        gap_ms=dt[dt>75].tolist(),median_interval_ms=float(np.median(dt)),
        min_match_fraction=float(stats[1:,1].min()),iteration_limit_hits=int(sum(stats[1:,0]>=12)),
        max_error_m=float(err.max()),max_error_time_s=float(table[err.argmax(),0]),
        median_processing_ms=float(np.median(stats[:,3])),
        over_50ms=int(sum(stats[:,3]>50)),map_vertices_verified=len(points))
    (root/'checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    verify(p.parse_args().root)
