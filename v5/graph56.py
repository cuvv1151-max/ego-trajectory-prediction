"""Multi-session SE(2) graph with a fixed prior map, no reference poses."""
import json
from pathlib import Path
import numpy as np
from v5.prepare56 import ROOT, OUT
from v5.retrieve55 import DEST
from v5.graph54 import relative, optimize, rotate


def planar(T):
    return np.stack([T[...,0,3], T[...,1,3], np.arctan2(T[...,1,0], T[...,0,0])],axis=-1)


def solve(path, indices, anchors):
    if len(indices)<2 or len(set(indices))!=len(indices) or sorted(indices)!=indices:
        raise ValueError('Need multiple distinct chronological constraints')
    p = path[indices[0]]
    yaw = anchors[0,2]-p[2]
    before = np.column_stack([rotate(path[:,:2]-p[:2],yaw)+anchors[0,:2],path[:,2]+yaw])
    # Node zero represents the fixed prior frame. Repeat nodes start at one.
    n = np.arange(1,len(path))
    edges = np.vstack([np.column_stack([n,n+1]),
                       np.column_stack([np.zeros(len(indices),int),np.array(indices)+1])])
    obs = np.vstack([relative(path[:-1],path[1:]),anchors])
    sigma = np.vstack([np.tile([.05,.05,.005],(len(n),1)),
                       np.tile([.20,.20,.01],(len(indices),1))])
    after = optimize(np.vstack([np.zeros(3),before]),edges,obs,sigma)[1:]
    return before,after


def rigid_fit(path, indices, anchors):
    """Fit one global SE(2) correction using the same anchor residuals."""
    from scipy.optimize import least_squares
    def move(x):
        return np.column_stack([rotate(path[:,:2],x[2])+x[:2],path[:,2]+x[2]])
    def residual(x):
        e = move(x)[indices]-anchors
        e[:,2] = np.arctan2(np.sin(e[:,2]),np.cos(e[:,2]))
        return (e/[.20,.20,.01]).ravel()
    fit = least_squares(residual,np.zeros(3))
    if not fit.success:
        raise RuntimeError(fit.message)
    return move(fit.x)


def main():
    rows = json.loads((OUT/'queries.json').read_text())
    records = json.loads((DEST/'candidates.json').read_text())['fine']
    def load(label):
        data = json.loads((ROOT/label/'input.json').read_text())
        with np.load(ROOT/label/'poses.npz') as z:
            if not np.array_equal(z['times'],data['times']):
                raise ValueError(label)
            return {name:i for i,name in enumerate(data['names'])},z['poses']
    prior,A = load('prior')
    repeat,B = load('repeat')
    best = {}
    for r in records:
        if r.get('accepted') and r['overlap']>best.get(r['query'],{}).get('overlap',-1):
            best[r['query']] = r
    edges, anchors = [], []
    for q,r in sorted(best.items()):
        i = repeat.get(Path(rows[q]['name']).name)
        j = prior.get(Path(rows[r['match']]['name']).name)
        if i is not None and j is not None:
            edges.append((i,j))
            anchors.append(planar(A[j]@np.array(r['matrix'])))
    before,after = solve(planar(B),[i for i,j in edges],np.array(anchors))
    rigid = rigid_fit(before,[i for i,j in edges],np.array(anchors))
    np.savez(ROOT/'graph.npz',before=before,rigid=rigid,after=after,edges=edges,anchors=anchors)
    print('Repeat to prior indices',edges)


if __name__=='__main__':
    main()

