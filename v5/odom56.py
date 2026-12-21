"""Pairwise keyframe odometry using a BEV translation seed and 3D ICP."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v4.audit import transform
from v5.prepare56 import ROOT, PATHS
from v5.odometry import apply, voxel, target, align, predict


def grid(p):
    a = np.zeros((256,256))
    p = p[(p[:,2]>.45)&(p[:,2]<4)]
    xy = np.floor(p[:,:2]/.4).astype(int)+128
    i,j = xy[((xy>=32)&(xy<224)).all(axis=1)].T
    a[i,j] = 1
    return np.fft.rfft2(a)


def seed(previous, current, guess):
    score = np.fft.irfft2(previous*grid(apply(guess,current)).conj(),s=(256,256))
    shifts = np.arange(-22,23)
    peak = score[np.ix_(shifts,shifts)]
    if peak.max()<10:
        raise ValueError('No BEV support')
    delta = shifts[np.array(np.unravel_index(peak.argmax(),peak.shape))]
    init = guess.copy()
    init[:2,3] += .4*delta
    return init


def run(label):
    path = ROOT/label
    data = json.loads((path/'input.json').read_text())
    times = np.asarray(data['times'])
    poses, support = [np.eye(4)], []
    for i,name in enumerate(data['names']):
        p = np.fromfile(path/'scans'/name,'<f4').reshape(-1,5)[:,:3]
        r = np.linalg.norm(p,axis=1)
        p = apply(transform(data['calibrations'][i]),p[(r>2.5)&(r<50)])
        if i:
            guess = np.eye(4)
            if i>1:
                ratio = (times[i]-times[i-1])/(times[i-1]-times[i-2])
                guess = np.linalg.inv(poses[-1])@predict(poses[-2],poses[-1],ratio)
            init = seed(prev_grid,p,guess)
            step,_,frac,_ = align(voxel(p,.5),target(prev),init,iterations=18)
            poses.append(poses[-1]@step)
            support.append(frac)
        prev = voxel(p,.35)
        prev_grid = grid(p)
        if i%100==0:
            print(label,i,flush=True)
    np.savez(path/'poses.npz',times=times,poses=poses,support=support)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, PATHS))
