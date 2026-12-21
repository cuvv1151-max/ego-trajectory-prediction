"""V5.3. Negative control for a second deskew pass on released nuScenes scans."""
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from v4.audit import transform
from v5.odometry import apply, voxel, predict, align, target
from v5.paired52 import fingerprint
from v5.prepare52 import ROOT, SCENES

OUT = Path('artifacts/v53')
PERIOD = .05


def audit(root, data):
    receipt = json.loads((root/'base.json').read_text())
    if (fingerprint(root,data)!=receipt['inputs'] or
        hashlib.sha256((root/'base.npz').read_bytes()).hexdigest()!=receipt['output']):
        raise ValueError('Mismatch with V5.2')
    counts, angles = [], []
    for name in data['names']:
        raw=np.fromfile(root/'scans'/name,'<f4').reshape(-1,5)
        if len(raw)%32 or not np.all(raw[:,4].reshape(-1,32)==np.arange(32)):
            raise ValueError('Unexpected firing layout '+name)
        counts.append(len(raw))
        # Index phase versus raw azimuth; a consistency check, not a timing label.
        sample=raw[::32]
        keep=np.linalg.norm(sample[:,:3],axis=1)>2.5
        phase=np.arange(len(sample))/len(sample)
        diff=np.arctan2(sample[:,1],sample[:,0])-np.pi+2*np.pi*phase
        angles.append(np.abs((np.degrees(diff[keep])+180)%360-180))
    gaps=np.diff(data['times'])/1e6
    return dict(scans=len(counts),points=sum(counts),min_groups=min(counts)//32,max_groups=max(counts)//32,
                median_dt_ms=float(np.median(gaps)*1000),long_intervals=int(sum(gaps>.075)),
                ring0_phase_deg_p50_p95=np.percentile(np.concatenate(angles),[50,95]).tolist(),
                inputs=receipt['inputs'])


def deskew(points, indices, total, previous_step, dt):
    """Approximate each 32-return group at the middle of its time bin.
    Linear translation and constant angular speed in the local ego frame.
    """
    if total%32 or total<=0 or dt<=0:
        raise ValueError('Invalid time or group count')
    groups=total//32
    alpha=((np.arange(groups)+.5)/groups-1)*PERIOD/dt
    omega=Rotation.from_matrix(previous_step[:3,:3]).as_rotvec()
    rot=Rotation.from_rotvec(alpha[:,None]*omega).as_matrix()
    group=indices//32
    return np.einsum('nij,nj->ni',rot[group],points)+alpha[group,None]*previous_step[:3,3]


def replay(root,data,extra):
    # Keep the V5.2 files byte-identical for its source-hashed receipts.
    # An identity arm must reproduce every V5.2 baseline pose.
    times=np.array(data['times'])
    cal=transform(data['calibration'])
    poses,stats=[],[]
    local=deque(maxlen=5)
    anchor=None
    for i,name in enumerate(data['names']):
        start=time.perf_counter()
        raw=np.fromfile(root/'scans'/name,'<f4').reshape(-1,5)[:,:3]
        ranges=np.linalg.norm(raw,axis=1)
        keep=(ranges>2.5)&(ranges<55)&np.isfinite(raw).all(axis=1)
        cloud=apply(cal,raw[keep])
        if len(cloud)<100:
            raise ValueError(name)
        if extra and i>=2:
            step=np.linalg.inv(poses[-2])@poses[-1]
            cloud=deskew(cloud,np.flatnonzero(keep),len(raw),step,(times[i-1]-times[i-2])/1e6)
        if i==0:
            pose=np.eye(4)
            diag=(0,0.,0.)
        else:
            init=poses[-1] if i==1 else predict(poses[-2],poses[-1],
                (times[i]-times[i-1])/(times[i-1]-times[i-2]))
            pose,*diag=align(voxel(cloud,.55),model,init)
        poses.append(pose)
        if (anchor is None or np.linalg.norm(pose[:3,3]-anchor[:3,3])>.9
                or Rotation.from_matrix(anchor[:3,:3].T@pose[:3,:3]).magnitude()>.08):
            local.append(apply(pose,voxel(cloud,.30)))
            anchor=pose
            model=target(voxel(np.vstack(local),.35))
        stats.append([*diag,1000*(time.perf_counter()-start)])
    return np.stack(poses),np.array(stats)


def batch():
    OUT.mkdir(parents=True,exist_ok=True)
    audits={}
    for s in SCENES:
        root=ROOT/s
        data=json.loads((root/'input.json').read_text())
        audits[s]=audit(root,data)
        print(s,audits[s],flush=True)
    (OUT/'audit.json').write_text(json.dumps(audits,indent=2))
    for i,s in enumerate(SCENES):
        root=ROOT/s
        data=json.loads((root/'input.json').read_text())
        for arm in ('base','extra')[::(-1 if i%2 else 1)]:
            print('Running',s,arm,flush=True)
            poses,stats=replay(root,data,arm=='extra')
            if not np.isfinite(poses).all() or not np.isfinite(stats).all():
                raise ValueError(s)
            if arm=='base':
                with np.load(root/'base.npz') as prev:
                    np.testing.assert_array_equal(prev['times'],data['times'])
                    np.testing.assert_allclose(poses,prev['poses'],atol=1e-10,rtol=0)
            np.savez_compressed(OUT/f'{s}_{arm}.npz',poses=poses,stats=stats,times=data['times'])
            print('Verified',s,arm,len(poses),flush=True)


if __name__=='__main__':
    batch()
