"""Build ego and nearby actor inputs from available frames only."""
import numpy as np


def observations(pose, times, boxes, offsets, indices):
    """Five observed poses and five replay frames per scene. No future samples."""
    n = len(pose)
    yaw = pose[:,-1,2]
    c,s = np.cos(yaw),np.sin(yaw)
    rot = np.stack([c,-s,s,c],1).reshape(n,2,2)
    hist = (pose[:,:,:2]-pose[:,-1:,:2]) @ rot
    dt = np.diff(times,axis=1)
    t = times-times[:,-1:]
    coeff = np.linalg.pinv(np.stack([t*t,t,np.ones_like(t)],2))
    fit = (coeff @ hist)[:,:,0]
    x = np.zeros((n,21))
    x[:,:8] = hist[:,:4].reshape(n,8)
    x[:,8:12] = dt
    x[:,17:19] = np.column_stack([fit[:,1],2*fit[:,0]])
    a = np.zeros((n,5,5,5))
    for i in range(n):
        frames = [boxes[offsets[i*65+j]:offsets[i*65+j+1]] for j in indices]
        actors = frames[-1]
        if not len(actors):
            continue
        local = (actors[:,1:3]-pose[i,-1,:2]) @ rot[i]
        dist = np.linalg.norm(local,axis=1)
        near = np.argsort(dist)[:5]
        near = near[dist[near]<=40]
        prev = [{r[0]:r[1:3] for r in frame} for frame in frames]
        for j,k in enumerate(near):
            key = actors[k,0]
            for h,lookup in enumerate(prev):
                if key in lookup:
                    pt = (lookup[key]-pose[i,-1,:2]) @ rot[i]
                    a[i,j,h] = [*pt/40,*((pt-hist[i,h])/40),1]
        eligible = np.flatnonzero((local[:,0]>0)&(local[:,0]<40)&(abs(local[:,1])<2))
        if not len(eligible):
            continue
        k = eligible[local[eligible,0].argmin()]
        key = actors[k,0]
        x[i,12:15] = [1,*local[k]]
        obs = []
        for lookup in prev[::-1]:
            if key not in lookup:
                break
            obs.append(((lookup[key]-pose[i,-1,:2]) @ rot[i])[0])
        if len(obs)>=2:
            x[i,15:17] = [1,(obs[0]-obs[1]+hist[i,-2,0])/dt[i,-1]]
        if len(obs)>=3:
            tt = t[i,-len(obs):]
            tt = tt-tt.mean()
            x[i,19:21] = [1,tt @ obs[::-1]/(tt @ tt)]
    return x,a
