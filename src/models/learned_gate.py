"""History-only features and a regularized logistic residual gate."""

import numpy as np


def inputs(ego, points, times, axis, ids, interaction=True):
    """Four ego speeds, five tracked positions, microsecond times and selected IDs."""
    assert len(ego) == 4 and len(times) == len(points) == len(ids) == 5
    e = np.log1p(np.clip(ego, 0, 10) * 20)
    x = [*e, e[-1] - e[-2], max(e), sum(v < 0.05 for v in ego)]
    if not interaction:
        return np.array(x)
    xy = np.array([a if a is not None else [np.nan, np.nan] for a in points])
    dv = np.diff(xy, axis=0) / (np.diff(times)[:, None] / 1e6)
    valid = np.isfinite(dv).all(1)
    f = np.clip(np.nan_to_num(dv @ axis), -5, 5)
    stable = bool(ids[-1]) and len(set(ids)) == 1
    signal = stable and min(f[-2:]) >= 0.5
    accel = (f[-1] - f[-2]) if valid[-2:].all() else 0.0
    return np.array(
        [*x, bool(ids[-1]), stable, signal, *valid, *f, accel, f[-1] - ego[-1]],
        dtype=float,
    )


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit(x, y):
    mu = x.mean(0)
    sd = x.std(0).clip(0.1)
    z = np.column_stack([np.ones(len(x)), np.clip((x - mu) / sd, -6, 6)])
    b = np.zeros(z.shape[1])
    penalty = np.eye(len(b)) * 5
    penalty[0, 0] = 0
    for _ in range(40):
        prob = sigmoid(z @ b)
        h = z.T @ (z * (prob * (1 - prob))[:, None]) + penalty
        step = np.linalg.solve(h, z.T @ (prob - y) + penalty @ b)
        b -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return dict(mu=mu, sd=sd, b=b)


def risk(x, model):
    z = np.clip((x - model["mu"]) / model["sd"], -6, 6)
    return sigmoid(model["b"][0] + z @ model["b"][1:])


def weight(speed, prob, cut, threshold):
    """Only reduce the learned correction when ego has been nearly stationary."""
    quiet = np.max(speed[:, -2:], axis=1) < 0.05
    return 1.0 - cut * (quiet & (prob < threshold))
