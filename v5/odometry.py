"""V5.1 CPU scan-to-local-map point-to-plane ICP, no reference poses."""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from v4.audit import transform

DEFAULT = Path('artifacts/v51/scene-0001')


def apply(T, p):
    return p @ T[:3,:3].T + T[:3,3]


def rigid(rotvec, translation):
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3,3] = translation
    return T


def voxel(p, size):
    # One measured point per occupied cell; use a collision-free packed grid.
    cells = np.floor(p / size).astype(np.int64)
    cells -= cells.min(axis=0)
    keys = np.ravel_multi_index(cells.T, cells.max(axis=0)+1)
    return p[np.unique(keys,return_index=True)[1]]


def target(points):
    tree = cKDTree(points)
    _, ids = tree.query(points,k=10)
    groups = points[ids]
    groups -= groups.mean(axis=1,keepdims=True)
    values, vectors = np.linalg.eigh(groups.transpose(0,2,1) @ groups)
    good = (values[:,1] > 1e-5) & (values[:,0] < .2*values[:,1])
    if good.sum() < 100:
        raise ValueError('Insufficient planar support')
    return cKDTree(points[good]),vectors[good,:,0]


def align(source, model, initial, iterations=12):
    tree,normals = model
    pose = initial.copy()
    for step in range(iterations):
        world = apply(pose,source)
        dist,ids = tree.query(world,distance_upper_bound=1.2 if step<3 else .7)
        valid = np.isfinite(dist)
        if valid.sum() < 100:
            raise ValueError('Insufficient correspondences')
        q = world[valid]
        n = normals[ids[valid]]
        residual = ((q-tree.data[ids[valid]])*n).sum(axis=1)
        # Rotate around the current sensor origin in world coordinates.
        J = np.column_stack((np.cross(q-pose[:3,3],n),n))
        w = 1/np.sqrt(1+(residual/.10)**2)
        dx,_,rank,_ = np.linalg.lstsq(J*w[:,None],-residual*w,rcond=1e-7)
        if rank < 6:
            raise ValueError('Unobservable pose')
        pose[:3,:3] = Rotation.from_rotvec(dx[:3]).as_matrix() @ pose[:3,:3]
        pose[:3,3] += dx[3:]
        if step>=3 and np.linalg.norm(dx[:3])<1e-4 and np.linalg.norm(dx[3:])<.001:
            break
    return pose,step+1,valid.mean(),np.median(np.abs(residual))


def predict(prev, last, ratio):
    inc = np.linalg.inv(prev) @ last
    return last @ rigid(Rotation.from_matrix(inc[:3,:3]).as_rotvec()*ratio, inc[:3,3]*ratio)


def run(root, *, output=None, anchor_scale=1.0):
    data = json.loads((root/'input.json').read_text())
    times = np.asarray(data['times'])
    cal = transform(data['calibration'])
    poses, stats, overview = [], [], []
    local = deque(maxlen=5)
    anchor = None
    for i,name in enumerate(data['names']):
        start = time.perf_counter()
        raw = np.fromfile(root/'scans'/name,'<f4').reshape(-1,5)[:,:3]
        ranges = np.linalg.norm(raw,axis=1)
        cloud = apply(cal,raw[(ranges>2.5)&(ranges<55)&np.isfinite(raw).all(axis=1)])
        if len(cloud)<100:
            raise ValueError(name)
        if i==0:
            pose = np.eye(4)
            diagnostics = (0,0.,0.)
        else:
            init = poses[-1] if i==1 else predict(poses[-2],poses[-1],
                (times[i]-times[i-1])/(times[i-1]-times[i-2]))
            pose,*diagnostics = align(voxel(cloud,.55),model,init)
        poses.append(pose)
        if (anchor is None or np.linalg.norm(pose[:3,3]-anchor[:3,3])>.9*anchor_scale
                or Rotation.from_matrix(anchor[:3,:3].T@pose[:3,:3]).magnitude()>.08*anchor_scale):
            world = apply(pose,voxel(cloud,.30))
            local.append(world)
            overview.append(world)
            anchor = pose
            model = target(voxel(np.vstack(local),.35))
        stats.append([*diagnostics,1000*(time.perf_counter()-start)])
        if i%50==0:
            print(i,len(times),np.round(pose[:3,3],2),flush=True)
    np.savez_compressed(output or root/'odometry.npz',times=times,poses=poses,stats=stats,
                        points=voxel(np.vstack(overview),.22))
    print('Saved',len(poses),'poses and',len(overview),'map scans')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    run(p.parse_args().root)
