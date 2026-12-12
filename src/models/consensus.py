"""Aggregate selected trajectories in a shared ego frame, never raw mode indices."""
import numpy as np


def combine(plans, mode):
    """Input shape (batch, models, steps, xy). Medoid ties use member order."""
    if plans.ndim != 4 or plans.shape[1] < 1 or plans.shape[-1] != 2:
        raise ValueError("Expected (batch, members, steps, 2)")
    if not np.isfinite(plans).all():
        raise ValueError("Non-finite trajectory")
    if mode == "mean":
        return plans.mean(axis=1)
    if mode == "medoid":
        distances = np.linalg.norm(plans[:, :, None] - plans[:, None], axis=-1)
        choice = distances.mean(axis=(2, 3)).argmin(axis=1)
        return plans[np.arange(len(plans)), choice]
    raise ValueError(mode)
