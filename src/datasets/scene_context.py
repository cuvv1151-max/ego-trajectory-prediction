"""Ego and vehicle tokens for a scene encoder, built from a runner_v2 Context (v2).

Everything is expressed in the current ego frame: x forward, y left, metres, angles relative
to the ego heading. Only the Context is read, so nothing after the current frame can leak in.
Map polylines and traffic lights are added in a later step.
"""
from dataclasses import dataclass

import numpy as np

AGENT_FEATURES = ("x", "y", "cos", "sin", "length", "width", "valid")


@dataclass(frozen=True)
class SceneTokens:
    """ego: (n, 5, 4) x, y, cos, sin of the observed ego poses; the last row is (0, 0, 1, 0).
    times: (n, 5) seconds relative to the current frame.
    speed: (n,) current ego speed in m/s.
    agents: (n, k, 5, 7) per vehicle and observed frame: x, y, cos, sin, length, width, valid.
    mask: (n, k) True where a vehicle slot is used.
    ids: (n, k) vehicle ids, -1 for unused slots.
    """
    ego: np.ndarray
    times: np.ndarray
    speed: np.ndarray
    agents: np.ndarray
    mask: np.ndarray
    ids: np.ndarray


def to_ego(points, pose):
    """Map coordinates (..., 2) into the frame of pose (x, y, yaw)."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = points - pose[:2]
    return np.stack([d[..., 0]*c + d[..., 1]*s, -d[..., 0]*s + d[..., 1]*c], -1)


def frame_rows(context, i, j):
    k = i*65 + j
    return context.boxes[context.offsets[k]:context.offsets[k+1]]


def scene_tokens(context, k=32, radius=60.):
    """The k vehicles nearest to the ego in the current frame, within radius metres,
    each with its rows in the five observed frames, matched by vehicle id."""
    n = len(context.state)
    now = context.history[:, -1]
    ego = np.zeros((n, 5, 4))
    agents = np.zeros((n, k, 5, len(AGENT_FEATURES)))
    mask = np.zeros((n, k), bool)
    ids = np.full((n, k), -1, np.int64)
    for i in range(n):
        pose = now[i]
        ego[i, :, :2] = to_ego(context.history[i, :, :2], pose)
        rel = context.history[i, :, 2] - pose[2]
        ego[i, :, 2], ego[i, :, 3] = np.cos(rel), np.sin(rel)
        current = frame_rows(context, i, context.current)
        if not len(current):
            continue
        dist = np.linalg.norm(current[:, 1:3] - pose[:2], axis=1)
        near = np.argsort(dist, kind="stable")[:k]
        near = near[dist[near] <= radius]
        chosen = current[near, 0].astype(np.int64)
        ids[i, :len(chosen)] = chosen
        mask[i, :len(chosen)] = True
        slot = {v: s for s, v in enumerate(chosen)}
        for h, j in enumerate(context.frames):
            for row in frame_rows(context, i, j):
                s = slot.get(int(row[0]))
                if s is None:
                    continue
                x, y = to_ego(row[1:3], pose)
                rel = row[3] - pose[2]
                agents[i, s, h] = [x, y, np.cos(rel), np.sin(rel), row[4], row[5], 1]
    times = context.times - context.times[:, -1:]
    return SceneTokens(ego, times, context.state[:, 3].copy(), agents, mask, ids)
