"""Directed lane and nearby traffic tokens from observed frames only."""
import numpy as np
from src.features.hdmap import match, project
from src.features.corridor import compatible, corridor

FIELDS = "strip moving path same_id opposite unmatched count".split()


def tokens(x, history, times, boxes, offsets, frames, layers):
    lines, _, _, graph = layers
    lengths = {k:np.linalg.norm(np.diff(v,axis=0),axis=1).sum() for k,v in lines.items()}
    n = len(x)
    out = np.zeros((n,5,14),np.float32)
    audit = np.zeros((n,len(FIELDS)),int)
    records, points = [], []
    for i, (px,py,yaw) in enumerate(history[:,-1]):
        def frame(j):
            k = i*65+frames[j]
            return boxes[offsets[k]:offsets[k+1]]
        now = frame(-1)
        c,s = np.cos(yaw),np.sin(yaw)
        rotation = np.array([[c,-s],[s,c]])
        xy = (now[:,1:3]-[px,py])@rotation
        strip = np.flatnonzero((xy[:,0]>0)&(xy[:,0]<40)&(abs(xy[:,1])<2))
        lead = strip[xy[strip,0].argmin()] if len(strip) else -1
        speed = -x[i,6]/x[i,11]
        audit[i,:2] = lead>=0,speed>=1
        past = [{r[0]:r for r in frame(j)} for j in (-2,-3)]
        for j in np.flatnonzero((xy[:,0]>0)&(np.linalg.norm(xy,axis=1)<40)):
            row = now[j]
            heading = np.cos(row[3]-yaw)
            if j==lead:
                audit[i,4] = heading<-.5
            if any(row[0] not in p for p in past):
                continue
            tr = np.array([row,*[p[row[0]] for p in past]])
            loc = (tr[:,1:3]-[px,py])@rotation
            v = np.diff(loc,axis=0)/np.diff(times[i,-1:-4:-1])[:,None]
            records.append((i,j==lead,speed,heading,loc[0],v,row[0]))
            points.append(row[1:4])
    if not records:
        return out,audit
    pts = np.vstack([history[:,-1],history[:,-2],points])
    road,geo,_,_ = match(pts[:,:2],pts[:,2],*layers[:3])
    left = np.zeros(len(road))
    for k in np.unique(road[road!=0]):
        idx = np.flatnonzero(road==k)
        left[idx] = project(lines[k],pts[idx,:2])[-1]
    paths = [corridor(k,left[i],graph,lengths) if k and compatible(road[n+i],k,graph)
             else {} for i,k in enumerate(road[:n])]
    pools = [[] for _ in range(n)]
    for b,(i,islead,speed,h,(lon,lat),v,key) in enumerate(records,2*n):
        k = road[b]
        if islead:
            audit[i,5] = not k or not paths[i]
        if not k or not paths[i] or abs(geo[b,2])>np.pi/4 or v[0,0]<-1:
            continue
        gap = paths[i].get(k,np.inf)+lengths[k]-left[b]
        direct = 0<gap<=40
        if not direct and (h<.5 or abs(lat)>8):
            continue
        dist = gap if direct else np.hypot(lon,lat)
        feat = [1,direct,k==road[i],islead,dist/40,lon/40,lat/8,h,speed/15,
                (speed-v[0,0])/10,v[0,1]/5,(v[0,0]-v[1,0])/5,geo[i,3]*10,geo[i,5]]
        pools[i].append(((not direct,dist,key),feat))
    for i,pool in enumerate(pools):
        for j,(_,feat) in enumerate(sorted(pool)[:5]):
            out[i,j] = np.clip(feat,-3,3)
        audit[i,2:4] = out[i,0,1],out[i,0,1]*out[i,0,3]
        audit[i,6] = min(len(pool),5)
    np.testing.assert_array_equal(audit[:,0],x[:,12])
    return out,audit
