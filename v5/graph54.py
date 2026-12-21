"""Anchored SE(2) graph. The example uses synthetic measurements only."""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from v5.audit54 import OUT


def rotate(xy, theta):
    c, s = np.cos(theta), np.sin(theta)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([x*c-y*s, x*s+y*c], axis=-1)


def relative(a, b):
    return np.column_stack([rotate(b[:,:2]-a[:,:2], -a[:,2]), b[:,2]-a[:,2]])


def optimize(initial, edges, observations, sigma):
    i, j = edges.T
    def residual(x):
        p = np.vstack([initial[0], x.reshape(-1,3)])
        err = relative(p[i],p[j])-observations
        err[:,2] = np.arctan2(np.sin(err[:,2]),np.cos(err[:,2]))
        return (err/sigma).ravel()

    pattern = lil_matrix((3*len(edges), initial.size-3))
    for k, endpoints in enumerate(edges):
        for node in endpoints:
            if node:
                pattern[3*k:3*k+3,3*node-3:3*node] = 1
    fit = least_squares(residual, initial[1:].ravel(), jac_sparsity=pattern.tocsr(),
                        tr_options={'atol':1e-11,'btol':1e-11,'maxiter':1000})
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.vstack([initial[0], fit.x.reshape(-1,3)])


def example():
    a = np.linspace(0, 2*np.pi, 61)
    truth = np.column_stack([20*np.sin(a), 20*(1-np.cos(a)), a])
    rng = np.random.default_rng(54)
    z = relative(truth[:-1], truth[1:])
    z += rng.normal(size=z.shape)*[.03,.03,.003]+[0,0,.002]
    path = [np.zeros(3)]
    for step in z:
        p = path[-1]
        path.append(p+np.r_[rotate(step[:2],p[2]),step[2]])
    path = np.array(path)
    edges = np.vstack([np.column_stack([np.arange(60),np.arange(1,61)]),[60,0]])
    obs = np.vstack([z,[.04,-.03,.001]])
    sigma = np.vstack([np.tile([.03,.03,.003],(60,1)),[.08,.08,.005]])
    return truth, path, optimize(path, edges, obs, sigma)


def main():
    truth, before, after = example()
    metrics = {}
    for key, path in [('odometry',before),('graph',after)]:
        d = np.linalg.norm(path[:,:2]-truth[:,:2],axis=1)
        metrics[key] = dict(rmse_m=np.sqrt(np.mean(d*d)), endpoint_m=d[-1])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/'synthetic.json').write_text(json.dumps(metrics,indent=2))
    np.savez(OUT/'synthetic.npz', truth=truth, before=before, after=after)
    print(metrics)


if __name__ == '__main__':
    main()
