"""Logged trajectory targets and clip selection for 65-frame replay records."""
import numpy as np


def logged_xy(times, poses, anchor):
    pose = poses[:, anchor]
    grid = times[:, anchor, None] + .5 * np.arange(1, 7)
    assert np.all(grid[:, -1] <= times[:, -1] + .09)
    world = np.array([np.column_stack([np.interp(g, t, xy[:, j]) for j in range(2)])
                      for g, t, xy in zip(grid, times, poses)])
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    rot = np.stack([c, -s, s, c], axis=1).reshape(-1, 2, 2)
    return (world - pose[:, None, :2]) @ rot


def subset(d, use):
    ids = np.flatnonzero(use)
    starts = d["offsets"][65*ids]
    ends = d["offsets"][65*(ids+1)]
    parts = [d["boxes"][a:b] for a,b in zip(starts, ends)]
    counts = np.diff(d["offsets"]).reshape(-1,65)[ids].ravel()
    return dict(poses=d["poses"][ids], times=d["times"][ids],
                boxes=np.concatenate(parts), offsets=np.r_[0,counts.cumsum()])
