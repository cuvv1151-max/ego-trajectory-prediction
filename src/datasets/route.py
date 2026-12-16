"""Navigation for v2 planners: the roadblocks a drive passes through (docs/v2_dev.md).

nuPlan gives planners their route as roadblocks: lane groups and the lane group connectors
between them, taken from the logged drive. Parallel lanes share a lane group, so a route says
which road to take but not which lane.

The route of a clip starts at the clip's first planning tick and follows the whole logged drive,
not just the clip, for a fixed distance. A route cut at the end of the clip would differ
between vehicles that start within the clip and vehicles that keep holding, and so would leak
when the vehicle moves. Where the log ends first, the route continues along the lane graph,
taking the straightest successor.
"""
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np

DISTANCE = 200.  # metres of route ahead of the first planning tick
REACH = 5.  # a pose belongs to a lane only if a centerline point lies this close
TURN = np.pi/3  # and the lane heading differs from the pose heading by at most this


def read_groups(path):
    """Lane key, as in read_map (lane fid, or minus the lane connector fid), to roadblock id
    (lane group fid, or minus the lane group connector fid)."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        groups = {int(lane): int(group) for lane, group in
                  db.execute("select lane_fid, lane_group_fid from lanes_polygons")}
        groups.update({-int(k): -int(group) for k, group in
                       db.execute("select fid, lane_group_connector_fid from lane_connectors")
                       if group is not None})
    return groups


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def match_lanes(poses, index, reach=REACH, turn=TURN, k=16):
    """Lane key under each pose (x, y, yaw): the nearest centerline point within reach whose
    heading agrees with the pose. 0 where there is none."""
    if not len(poses):
        return np.zeros(0, np.int64)
    dist, idx = index.tree.query(poses[:, :2], k=k, distance_upper_bound=reach)
    valid = np.isfinite(dist)
    seg, point = np.divmod(np.where(valid, idx, 0), index.points.shape[1])
    ok = valid & (np.abs(wrap(index.heading[seg, point] - poses[:, 2:3])) <= turn)
    first = ok.argmax(1)
    return np.where(ok.any(1), index.key[seg[np.arange(len(poses)), first]], 0)


def thin(poses, step=1.):
    """Keep a pose each time the drive has moved step metres since the last kept one."""
    kept, last = [0], poses[0, :2]
    for j in range(1, len(poses)):
        if np.linalg.norm(poses[j, :2] - last) >= step:
            kept.append(j)
            last = poses[j, :2]
    return poses[kept]


def heading_at(line, end):
    a, b = (line[-2], line[-1]) if end else (line[0], line[1])
    return np.arctan2(b[1]-a[1], b[0]-a[0])


def length(line):
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def extend(key, remaining, lines, graph, limit=200):
    """Lane keys that continue from key along the straightest successors for remaining metres."""
    out = []
    while remaining > 0 and graph.get(key) and len(out) < limit:
        end = heading_at(lines[key], True)
        key = min(graph[key], key=lambda k: (abs(wrap(heading_at(lines[k], False) - end)), k))
        out.append(key)
        remaining -= length(lines[key])
    return out


def consistent(keys, graph):
    """Lane keys in order of first appearance, without a lane that the lane graph cannot reach
    between its neighbours when the neighbours connect directly.

    Poses at the joint of two lanes can match either one, so a key may reappear; only its first
    appearance counts. Near a fork, a pose can briefly match the branch not taken."""
    keys = list(dict.fromkeys(keys))
    changed = True
    while changed:
        changed = False
        for j in range(1, len(keys)-1):
            a, k, b = keys[j-1], keys[j], keys[j+1]
            if b in graph.get(a, ()) and (k not in graph.get(a, ()) or b not in graph.get(k, ())):
                del keys[j]
                changed = True
                break
    return keys


def route_ahead(poses, index, groups, lines, graph, distance=DISTANCE):
    """Roadblocks along the drive from poses[0] for distance metres, in order, without repeats.

    poses: (m, 3) the logged drive from the clip's first planning tick on, in time order.
    Returns (roadblocks, logged metres): how much of the route came from the log.
    """
    poses = thin(poses)
    travel = np.r_[0, np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).cumsum()]
    poses = poses[:np.searchsorted(travel, distance, side="right")]
    covered = float(travel[len(poses)-1])
    keys = consistent([int(k) for k in match_lanes(poses, index) if k], graph)
    if covered < distance and keys:
        keys += extend(keys[-1], distance - covered, lines, graph)
    route = [groups[k] for k in keys if k in groups]
    return tuple(dict.fromkeys(route)), covered
