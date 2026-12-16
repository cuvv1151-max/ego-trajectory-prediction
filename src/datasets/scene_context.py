"""Ego, vehicle, lane and traffic light tokens for a scene encoder (v2).

Everything is expressed in the current ego frame (x forward, y left, metres, angles relative
to the ego heading) as float32. Vehicles come from a runner_v2 Context, which holds no rows after the
current frame. Lanes come from the static map. Traffic lights are read for the current frame
only, so nothing after it can leak in.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from src.features.signals import COLORS

SIGNAL_FRAMES = (0, 1, 2, 3, 4, *range(9, 60, 5))  # frames stored in signals.npz, by position
SEGMENT_LENGTH = 20.
SEGMENT_POINTS = 10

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


def scene_tokens(context, k=48, radius=60.):
    """The k vehicles nearest to the ego in the current frame, within radius metres,
    each with its rows in the five observed frames, matched by vehicle id."""
    n = len(context.state)
    now = context.history[:, -1]
    ego = np.zeros((n, 5, 4), np.float32)
    agents = np.zeros((n, k, 5, len(AGENT_FEATURES)), np.float32)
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
    times = (context.times - context.times[:, -1:]).astype(np.float32)
    return SceneTokens(ego, times, context.state[:, 3].astype(np.float32), agents, mask, ids)


@dataclass(frozen=True)
class MapIndex:
    """Lane centerlines cut into segments of at most 20 m, each resampled to 10 points.

    points: (S, 10, 2) map coordinates; heading: (S, 10) tangent direction;
    key: (S,) lane fid, or minus the lane connector fid, as in read_map's lines;
    group: (S,) roadblock id from src.datasets.route.read_groups, 0 if not given.
    """
    points: np.ndarray
    heading: np.ndarray
    key: np.ndarray
    group: np.ndarray
    tree: cKDTree

    @classmethod
    def build(cls, lines, groups=None, length=SEGMENT_LENGTH, count=SEGMENT_POINTS):
        points, keys = [], []
        for key in sorted(lines):
            line = np.asarray(lines[key], float)
            line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]]
            if len(line) < 2:
                continue
            arc = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
            pieces = max(1, int(np.ceil(arc[-1]/length - 1e-9)))
            edges = np.linspace(0, arc[-1], pieces + 1)
            for a, b in zip(edges[:-1], edges[1:]):
                q = np.linspace(a, b, count)
                points.append(np.column_stack([np.interp(q, arc, line[:, 0]), np.interp(q, arc, line[:, 1])]))
                keys.append(key)
        points = np.asarray(points).reshape(-1, count, 2)
        step = np.gradient(points, axis=1)
        heading = np.arctan2(step[..., 1], step[..., 0])
        group = np.array([(groups or {}).get(k, 0) for k in keys], np.int64)
        return cls(points, heading, np.asarray(keys, np.int64), group, cKDTree(points.reshape(-1, 2)))


class Lights:
    """Traffic light colour per clip, frame and lane connector, read as v1's SignalContext reads it:
    1 red, 2 green, 0 for any other status or for conflicting reports."""

    def __init__(self, episode, frame, connector, status):
        self.states = {}
        for i, h, c, s in zip(episode, frame, connector, status):
            key = (int(i), SIGNAL_FRAMES[int(h)], int(c))
            value = COLORS.get(str(s), 0)
            self.states[key] = value if self.states.get(key, value) == value else 0

    @classmethod
    def load(cls, path, d):
        with np.load(path) as z:
            np.testing.assert_array_equal(z["T"], d["T"])
            return cls(z["episode"], z["frame"], z["connector"], z["status"])

    def at(self, clip, frame, connector):
        return self.states.get((clip, frame, connector), 0)


@dataclass(frozen=True)
class MapTokens:
    """lanes: (n, m, 10, 4) x, y, cos, sin of each segment point in the ego frame.
    attributes: (n, m, 4) connector, red light and green light at the current frame, and on route.
    mask: (n, m) True where a segment slot is used. keys: (n, m) segment keys, 0 if unused.
    segments: (n, m) row of each segment in the MapIndex, -1 if unused. With the ego pose, this
    is enough to rebuild lanes later (lane_points), so caches need not store the geometry.
    """
    lanes: np.ndarray
    attributes: np.ndarray
    mask: np.ndarray
    keys: np.ndarray
    segments: np.ndarray


def map_tokens(context, index, lights=None, routes=None, m=176, radius=60.):
    """The m lane segments nearest to the ego, among those with a point within radius metres.

    routes, if given, holds one sequence of roadblock ids per clip (src.datasets.route); a
    segment is on route when its roadblock is in its clip's sequence. Without routes the flag
    stays 0, which is the route-free variant.
    """
    n = len(context.state)
    count = index.points.shape[1]
    lanes = np.zeros((n, m, count, 4), np.float32)
    attributes = np.zeros((n, m, 4), np.float32)
    mask = np.zeros((n, m), bool)
    keys = np.zeros((n, m), np.int64)
    rows = np.full((n, m), -1, np.int64)
    now = context.history[:, -1]
    for i, near in enumerate(index.tree.query_ball_point(now[:, :2], radius)):
        if not near:
            continue
        pose = now[i]
        segments = np.unique(np.asarray(near) // count)
        gap = np.linalg.norm(index.points[segments] - pose[:2], axis=2).min(1)
        chosen = segments[np.lexsort((segments, gap))[:m]]
        used = len(chosen)
        mask[i, :used] = True
        keys[i, :used] = index.key[chosen]
        rows[i, :used] = chosen
        lanes[i, :used] = lane_points(index, chosen[None], pose[None])[0]
        connector = index.key[chosen] < 0
        attributes[i, :used, 0] = connector
        if lights is not None:
            for s in np.flatnonzero(connector):
                colour = lights.at(i, context.current, int(-index.key[chosen[s]]))
                if colour:
                    attributes[i, s, colour] = 1
        if routes is not None and len(routes[i]):
            attributes[i, :used, 3] = np.isin(index.group[chosen], np.asarray(routes[i]))
    return MapTokens(lanes, attributes, mask, keys, rows)


def lane_points(index, segments, poses):
    """(n, m, 10, 4) x, y, cos, sin in each ego frame for MapIndex rows (n, m); -1 rows are zero."""
    used = segments >= 0
    rows = np.where(used, segments, 0)
    points = index.points[rows] - poses[:, None, None, :2]
    c, s = np.cos(poses[:, 2])[:, None, None], np.sin(poses[:, 2])[:, None, None]
    rel = index.heading[rows] - poses[:, None, None, 2]
    out = np.stack([points[..., 0]*c + points[..., 1]*s, -points[..., 0]*s + points[..., 1]*c,
                    np.cos(rel), np.sin(rel)], -1).astype(np.float32)
    return np.where(used[..., None, None], out, np.float32(0))
