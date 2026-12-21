"""Compare odometry to ego poses after fixing only the first frame."""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from v4.audit import transform
from v5.odometry import DEFAULT


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def evaluate(times, poses, ref):
    if len(times)!=len(poses) or poses.shape!=ref.shape or np.any(np.diff(times)<=0):
        raise ValueError('Inconsistent sequence')
    truth = np.linalg.inv(ref[0]) @ ref
    errors = np.linalg.norm(poses[:,:3,3]-truth[:,:3,3],axis=1)
    length = np.linalg.norm(np.diff(truth[:,:3,3],axis=0),axis=1).sum()
    # Nearest endpoint to 1 second within half a normal scan period.
    offsets = times[None,:]-times[:,None]
    i,j = np.where(np.abs(offsets-1000000)<25000)
    if len(i)==0:
        raise ValueError('No one-second pairs')
    def relative(T):
        return np.linalg.inv(T[i]) @ T[j]
    delta = np.linalg.inv(relative(truth)) @ relative(poses)
    angle = np.rad2deg(Rotation.from_matrix(delta[:,:3,:3]).magnitude())
    summary = dict(scans=len(times),duration_s=float(times[-1]-times[0])/1e6,
                   intervals_over_75ms=int(sum(np.diff(times)>75000)),
                   reference_length_m=float(length),ate_rmse_m=rmse(errors),
                   final_position_error_m=float(errors[-1]),pairs_1s=len(i),
                   rpe_1s_translation_rmse_m=rmse(np.linalg.norm(delta[:,:3,3],axis=1)),
                   rpe_1s_rotation_rmse_deg=rmse(angle))
    return summary,truth,errors


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(root/'odometry.npz') as f:
        times,poses,stats,points = (f[k] for k in ('times','poses','stats','points'))
    reference = json.loads((root/'reference.json').read_text())
    if not np.array_equal(times,[r['timestamp'] for r in reference]):
        raise ValueError('Reference timestamps differ')
    s,truth,errors = evaluate(times,poses,np.stack([transform(r) for r in reference]))
    s.update(mean_ms=float(stats[:,3].mean()),p95_ms=float(np.percentile(stats[:,3],95)),
             scans_per_second=float(1000/stats[:,3].mean()),map_points=len(points))
    print(json.dumps(s,indent=2))
    (root/'metrics.json').write_text(json.dumps(s,indent=2,allow_nan=False))
    sec = (times-times[0])/1e6
    np.savetxt(root/'trajectory.csv',np.column_stack((sec,poses[:,:3,3],truth[:,:3,3],errors,stats)),
               delimiter=',',fmt='%.7f',comments='',
               header='seconds,x,y,z,ref_x,ref_y,ref_z,error_m,iterations,match_fraction,median_abs_residual_m,ms')
    fig,(ax,b)=plt.subplots(2,1,figsize=(12,7),height_ratios=[3,1],layout='constrained')
    fig.suptitle('V5.1    /    '+root.name+'    /    LiDAR odometry',fontsize=17)
    p=points[(points[:,2]>.25)&(points[:,2]<5)]
    ax.scatter(p[:,0],p[:,1],s=.18,c='#799baa',alpha=.45,linewidths=0)
    ax.plot(truth[:,0,3],truth[:,1,3],color='#123261',lw=3,label='Reference')
    ax.plot(poses[:,0,3],poses[:,1,3],color='#fd632a',ls='--',lw=2,label='ICP')
    ax.set_aspect('equal',adjustable='datalim')
    ax.set(xlabel='Forward (m)',ylabel='Left (m)')
    ax.legend(loc='upper left')
    b.plot(sec,errors,color='#00887c')
    b.fill_between(sec,errors,alpha=.13,color='#00887c')
    b.set(xlabel='Time (s)',ylabel='3D error (m)',xlim=(0,sec[-1]),ylim=(0,None))
    b.grid(alpha=.2)
    fig.savefig(root/'trajectory.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=type(DEFAULT),default=DEFAULT)
    report(p.parse_args().root)
