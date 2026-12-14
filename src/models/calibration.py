"""Per-horizon calibration of a base trajectory model (round 6.5, fix A).

x' = a_k * x and y' = y + c_k * v0, where v0 is the constant-velocity speed of the prior.
Both terms vanish for a stationary vehicle. Fitted by least squares on moving clips only.
"""
import numpy as np

DT = .5
MIN_SPEED = .5


def speed(prior):
    """Constant-velocity speed implied by the first prior point, half a second ahead."""
    return np.linalg.norm(np.asarray(prior)[:, 0], axis=1)/DT


def fit(pred, truth, prior, min_speed=MIN_SPEED):
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    v0 = speed(prior)
    m = v0 >= min_speed
    if m.sum() < 100:
        raise ValueError("Too few moving clips to calibrate")
    x, xt = pred[m, :, 0], truth[m, :, 0]
    a = (x*xt).sum(0)/(x*x).sum(0)
    c = ((truth[m, :, 1]-pred[m, :, 1])*v0[m, None]).sum(0)/(v0[m]**2).sum()
    return a, c, int(m.sum())


def apply(pred, prior, a, c):
    out = np.array(pred, dtype=float, copy=True)
    out[:, :, 0] *= a
    out[:, :, 1] += np.outer(speed(prior), c)
    return out.astype(np.asarray(pred).dtype)
