"""Fill empty forward strips using directed lane distance and observed tracks."""
import numpy as np
from src.features.hdmap import match, project


def corridor(lane, remaining, graph, lengths, limit=40.):
    # Offset is the directed distance from ego to the beginning of each lane.
    offsets = {lane: remaining-lengths[lane]}
    while remaining < limit and len(graph[lane]) == 1:
        lane = graph[lane][0]
        if lane in offsets:
            break
        offsets[lane] = remaining
        remaining += lengths[lane]
    return offsets


def compatible(prev, lane, graph):
    return prev != 0 and (prev == lane or lane in graph[prev])


def fill(x, history, times, boxes, offsets, frames, layers, selected=None):
    """Mutate only missing lead fields. Return per-episode diagnostics."""
    lines, _, _, graph = layers
    lengths = {k:np.linalg.norm(np.diff(v,axis=0),axis=1).sum() for k,v in lines.items()}
    # Columns: source (1 same, 2 successor), arc gap, inward proxy, lead slowdown,
    # ego history mismatch, diverging route, same-path curvature.
    info = np.zeros((len(x),7))
    origins, tracks, current, previous = [], [], [], []
    for i in np.flatnonzero((x[:,12]==0)&(-x[:,6]/x[:,11]>=1)):
        def frame(j):
            k = i*65+frames[j]
            return boxes[offsets[k]:offsets[k+1]]
        now = frame(-1)
        delta = now[:,1:3]-history[i,-1,:2]
        yaw = history[i,-1,2]
        ahead = delta @ np.array([np.cos(yaw),np.sin(yaw)])
        ids = np.flatnonzero((ahead>0)&(np.linalg.norm(delta,axis=1)<40))
        if not len(ids):
            continue
        past = [{r[0]:r for r in frame(j)} for j in (-2,-3,-4,-5)]
        for j in ids:
            track = [now[j]]
            for lookup in past:
                if now[j,0] not in lookup:
                    break
                track.append(lookup[now[j,0]])
            if len(track)<3:
                continue
            origins.append(i)
            tracks.append(np.asarray(track))
            current.append(now[j][1:4])
            previous.append(track[1][1:4])
    if not origins:
        return info
    origins = np.asarray(origins)
    ego, inv = np.unique(origins,return_inverse=True)
    n,m = len(ego),len(origins)
    points = np.vstack([history[ego,-1],history[ego,-2],current,previous])
    road,geo,_,_ = match(points[:,:2],points[:,2],*layers[:3])
    left = np.zeros(len(road))
    for k in np.unique(road[road!=0]):
        ids = np.flatnonzero(road==k)
        left[ids] = project(lines[k],points[ids,:2])[-1]
    paths = {}
    for a,i in enumerate(ego):
        k = road[a]
        if not k or not compatible(road[n+a],k,graph):
            info[i,4] = 1
            continue
        paths[i] = corridor(k,left[a],graph,lengths)
        last = next(reversed(paths[i]))
        info[i,5] = len(graph[last])>1 and paths[i][last]+lengths[last]<40
    for j,i in enumerate(origins):
        a,b = inv[j],2*n+j
        k = road[b]
        if i not in paths or k not in paths[i] or abs(geo[b,2])>np.pi/4:
            continue
        gap = paths[i][k]+lengths[k]-left[b]
        if not 0 < gap <= 40 or (info[i,0] and gap>=info[i,1]):
            continue
        tr = tracks[j]
        yaw = history[i,-1,2]
        c,s = np.cos(yaw),np.sin(yaw)
        local = (tr[:,1:3]-history[i,-1,:2]) @ np.array([[c,-s],[s,c]])
        dt = times[i,-1]-times[i,-2]
        if local[0,0]-local[1,0] < -dt:
            continue
        t = times[i,::-1][:len(tr)]
        t = t-t.mean()
        speed = np.linalg.norm(np.diff(tr[:3,1:3],axis=0),axis=1)/(-np.diff(t[:3]))
        inward = (not compatible(road[b+m],k,graph) and road[b+m]!=0 and
                  abs(local[1,1])-abs(local[0,1])>.2)
        info[i,:4] = [1 if k==road[a] else 2,gap,inward,speed[1]-speed[0]>.5]
        info[i,6] = abs(geo[a,3])
        if selected is not None:
            selected(i, gap, geo[a], geo[b], tr, k != road[a])
        x[i,12:17] = [1,*local[0],1,(local[0,0]-local[1,0]+x[i,6])/dt]
        x[i,19:21] = [1,t @ local[:,0]/(t @ t)]
    return info
