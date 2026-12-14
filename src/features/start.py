"""Fourteen start features in the order expected by the gate and expert checkpoints."""
import numpy as np

from src.features.observations import observations


FEATURES = ("speed", "previous", "stop_seconds", "accel", "recent_accel",
            "lead", "gap", "lateral", "pair", "relative", "lead_speed", "moving",
            "trend_valid", "trend")


def features(raw):
    dt = raw[:, 8:12]
    xy = np.concatenate([raw[:, :8].reshape(-1, 4, 2), np.zeros((len(raw), 1, 2))], 1)
    v = np.diff(xy, axis=1)/dt[:, :, None]
    speed = np.linalg.norm(v, axis=2)
    stopped = np.cumprod((speed < .5)[:, ::-1], axis=1)[:, ::-1]
    duration = (stopped*dt).sum(1)
    pair = raw[:, 15]
    lead_speed = (raw[:, 16]+v[:, -1, 0])*pair
    return np.column_stack([speed[:, -1], speed[:, -2], duration, raw[:, 18],
        (v[:, -1, 0]-v[:, -2, 0])*2/dt[:, -2:].sum(1), raw[:, 12], raw[:, 13],
        abs(raw[:, 14]), pair, raw[:, 16], lead_speed, lead_speed > .5, raw[:, 19], raw[:, 20]])


def initial_features(d):
    """Restrict training examples to the same five frames available at the first plan."""
    raw, _ = observations(
        d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"], range(5)
    )
    return features(raw)
