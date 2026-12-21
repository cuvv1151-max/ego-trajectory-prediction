"""Reference-only evaluation after graph estimation."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v4.audit import transform
from v5.prepare56 import ROOT, PATHS


def errors(xy, truth):
    if xy.shape != truth.shape or not len(xy) or not np.isfinite(xy-truth).all():
        raise ValueError('Invalid trajectory')
    d = np.linalg.norm(xy-truth,axis=1)
    return dict(rmse_m=np.sqrt(np.mean(d*d)),end_m=d[-1])


def main():
    summary = {}
    refs = {}
    fig, ax = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for label in PATHS:
        path = ROOT/label
        rows = json.loads((path/'reference.json').read_text())
        ref = refs[label] = np.stack([transform(r) for r in rows])
        truth = (np.linalg.inv(ref[0])@ref)[:,:2,3]
        with np.load(path/'poses.npz') as z:
            if not np.array_equal(z['times'],[r['timestamp'] for r in rows]):
                raise ValueError(label)
            t = (z['times']-z['times'][0])/1e6
            actual = z['poses'][:,:2,3]
            summary[label] = dict(frames=len(t), seconds=t[-1],
                length_m=np.linalg.norm(np.diff(truth,axis=0),axis=1).sum(),
                **errors(actual,truth))
        if label=='long':
            ax[0].plot(*truth.T,label='Reference',color='#164268',lw=3)
            ax[0].plot(*actual.T,label='LiDAR odometry',color='#dc672a',ls='--')
            ax[0].set(title='Long run | first pose aligned',xlabel='x (m)',ylabel='y (m)')
            ax[0].set_aspect('equal',adjustable='datalim')
    truth = (np.linalg.inv(refs['prior'][0])@refs['repeat'])[:,:2,3]
    times = np.array([r['timestamp'] for r in json.loads((ROOT/'repeat/reference.json').read_text())])
    t = (times-times[0])/1e6
    with np.load(ROOT/'graph.npz') as z:
        idx = z['edges'][:,0]
        summary['constraints'] = idx.tolist()
        ax[1].axvspan(t[idx[0]],t[idx[-1]],color='#e3ebef',label='Match span')
        for key,color,name in [('before','#dc672a','One match'),('rigid','#7254ad','Rigid (6)'),('after','#008473','Graph (6)')]:
            xy = z[key][:,:2]
            summary[key] = dict(**errors(xy,truth),
                beyond=errors(xy[idx[-1]+1:],truth[idx[-1]+1:]))
            ax[1].plot(t,np.linalg.norm(xy-truth,axis=1),color=color,label=name)
    ax[1].set(title='Repeat drive | fixed prior frame',xlabel='Time (s)',ylabel='XY error (m)')
    for a in ax:
        a.grid(alpha=.2)
        a.legend(fontsize=8)
    fig.savefig(ROOT/'comparison.png',dpi=120)
    data = json.dumps(summary,indent=2,allow_nan=False)
    (ROOT/'metrics.json').write_text(data)
    print(data)


if __name__=='__main__':
    main()

