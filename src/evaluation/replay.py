"""Post-rollout metrics and ground-truth groups. Never use future labels for inference."""
import numpy as np
from scipy.spatial import cKDTree

from src.features.hdmap import inside
from src.models.bicycle import DT, intersects


def contacts(pose,boxes,offsets):
    # Pair each actor with the corresponding ego at the same log timestamp.
    rows = np.repeat(np.arange(len(offsets)-1),np.diff(offsets))
    delta = rows%65-4
    keep = delta>=0
    keep_indices = np.flatnonzero(keep)
    scene = rows[keep]//65
    tick = delta[keep]
    hit = np.zeros(pose.shape[:2],bool)
    for chunk in np.array_split(np.arange(len(scene)),12):
        i,j = scene[chunk],tick[chunk]
        yes = intersects(pose[i,j],boxes[keep_indices[chunk],1:])
        hit[i[yes],j[yes]] = True
    return hit


def off_map(pose,rings):
    tree = cKDTree(pose[:,:,0:2].reshape(-1,2))
    covered = np.zeros(len(tree.data),bool)
    for ring in rings:
        covered[inside(tree,ring)] = True
    return ~covered.reshape(pose.shape[:2])


def align(trace,times):
    j = np.minimum(np.floor(times/DT).astype(int),trace.shape[1]-2)
    i = np.arange(len(trace))[:,None]
    return trace[i,j,:3]+(times/DT-j)[:,:,None]*(trace[i,j+1,:3]-trace[i,j,:3])


def measure(pose,truth,boxes,offsets,rings,trace=None):
    hit = contacts(pose,boxes,offsets)
    off = off_map(pose,rings)
    d = np.linalg.norm(pose[:,1:,:2]-truth[:,1:,:2],axis=2)
    motion = np.linalg.norm(np.diff(pose[:,:,:2],axis=1),axis=2).sum(1)
    recorded = np.linalg.norm(np.diff(truth[:,:,:2],axis=1),axis=2).sum(1)
    # Closest recorded waypoint at rollout end, capped at the logged length.
    last = np.linalg.norm(truth[:,:,:2]-pose[:,-1:,:2],axis=2).argmin(1)
    arc = np.cumsum(np.linalg.norm(np.diff(truth[:,:,:2],axis=1),axis=2),axis=1)
    progress = np.column_stack([np.zeros(len(last)),arc])[np.arange(len(last)),last]
    out = dict(overlap=hit[:,1:].any(1),off_map=off[:,1:].any(1),
               mean_error=d.mean(1),final_error=d[:,-1],distance=motion,
               progress=progress,shortfall=recorded-progress)
    if trace is not None:
        out.update(accel_rms=np.sqrt((trace[:,1:,5]**2).mean(1)),
                   jerk_rms=np.sqrt(((np.diff(trace[:,:,5],axis=1)/DT)**2).mean(1)))
    return {k:v.astype(float) for k,v in out.items()}


def stats(trace,d,rings):
    np.testing.assert_allclose(trace[:,0,:3],d["poses"][:,4])
    pose = align(trace,d["times"][:,4:])
    metrics = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],rings,trace)
    metrics["reaches_2m"] = (np.linalg.norm(pose[:,:,:2]-pose[:,:1,:2],axis=2).max(1)>=2).astype(float)
    assert all(np.isfinite(v).all() for v in metrics.values())
    return metrics


def groups(d):
    xy = d["poses"][:,:, :2]
    v = np.linalg.norm(xy[:,4]-xy[:,3],axis=1)/(-d["times"][:,3])
    peak = np.linalg.norm(xy[:,4:]-xy[:,4:5],axis=2).max(1)
    low = v < .5
    masks = dict(start=low & (peak>=2), hold=low & (peak<=.5),
                 creep=low & (peak>.5) & (peak<2), moving=~low)
    assert (np.sum(list(masks.values()),axis=0)==1).all()
    return dict(all=np.ones(len(v),bool),**masks)
