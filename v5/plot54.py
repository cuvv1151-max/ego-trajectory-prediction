"""Show the first accepted match and a separate synthetic check."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from v5.retrieve54 import OUT, cloud, elevated, apply


def main():
    rows, matches = [json.loads((OUT/f'{n}.json').read_text()) for n in ('queries','matches')]
    m = next(r for r in matches if r['accepted'])
    i, j = m['query'], m['match']
    a = elevated(cloud(rows[i]))
    b = elevated(cloud(rows[j]))
    fig, axes = plt.subplots(1,3,figsize=(11,4),layout='constrained')
    for ax, p, name in zip(axes, [a,apply(np.array(m['matrix']),a)], ['Raw scans','After ICP']):
        ax.scatter(*b[:,:2].T,s=1,c='#12528d',label=f'Prior {j}')
        ax.scatter(*p[:,:2].T,s=1,c='#e56828',alpha=.65,label=f'Query {i}')
        ax.set(xlim=(-30,30),ylim=(-30,30),title=f'nuScenes  |  {name}')
        ax.legend(loc='upper right',markerscale=4,fontsize=8)
    with np.load(OUT/'synthetic.npz') as data:
        for key,name,color in [('before','Odometry','#e56828'),('after','Optimized','#008673'),
                               ('truth','Reference','#14304f')]:
            axes[2].plot(*data[key][:,:2].T,'--' if key=='truth' else '-',color=color,label=name)
    axes[2].set(title='Synthetic only  |  SE(2) graph',xlim=(-24,24),ylim=(-4,44))
    axes[2].legend(loc='center',fontsize=8)
    for ax in axes:
        ax.set_aspect('equal')
        ax.set(xlabel='x (m)',ylabel='y (m)')
        ax.grid(alpha=.15)
    fig.savefig(OUT/'pilot.png',dpi=125)


if __name__ == '__main__':
    main()
