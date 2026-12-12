import numpy as np


def extrapolate(history, dt, horizons):
    """The present position is the origin. Use the last observed velocity."""
    return np.outer(horizons, -history[-2] / dt)
