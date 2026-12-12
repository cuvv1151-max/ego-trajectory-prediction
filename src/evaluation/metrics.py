import numpy as np


def displacement(prediction, truth):
    """Return one Euclidean error per window and horizon."""
    if prediction.shape != truth.shape or truth.shape[1:] != (6, 2):
        raise ValueError("Expected matching [N, 6, 2] trajectories")
    return np.linalg.norm(prediction - truth, axis=2)
