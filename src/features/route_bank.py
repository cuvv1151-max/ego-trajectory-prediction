"""Three-second route proposals from the current pose, map and frozen forecasts."""
import numpy as np
from src.features.hdmap import match, project


def paths(lane,left,graph,lengths,limit):
    todo = [((lane,),left)]
    result = []
    while todo and len(result)<16:
        seq,dist = todo.pop()
        if dist>=limit:
            result.append(seq)
            continue
        if len(seq)>=12:
            continue
        for k in sorted(graph[seq[-1]],reverse=True):
            if k not in seq:
                todo.append((seq+(k,),dist+lengths[k]))
    return result


def curve(s,k):
    angle = s*k
    return np.stack([s*np.sinc(angle/np.pi),s*np.sinc(angle/(2*np.pi))*np.sin(angle/2)],-1)


def route(line,left,first_length,pose,s):
    arc = np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
    start = first_length-left
    points = np.column_stack([np.interp(start+s,arc,col) for col in line.T])
    origin = np.array([np.interp(start,arc,col) for col in line.T])
    # Preserve the initial world offset, taper it over the first 12 metres.
    points += np.maximum(1-s[:,None]/12,0)*(pose[:2]-origin)
    c,b = np.cos(pose[2]),np.sin(pose[2])
    return (points-pose[:2])@np.array([[c,-b],[b,c]])


def lengths_of(lines):
    return {k:np.linalg.norm(np.diff(v,axis=0),axis=1).sum() for k,v in lines.items()}


def proposals(pose,p,z,layers,lengths):
    # Sort speed profiles by prior, use the same profiles in both expansions.
    p = p[np.arange(len(p))[:,None],np.argsort(-z,axis=1)]
    s = np.linalg.norm(np.diff(p,axis=2,prepend=np.zeros_like(p[:,:,:1])),axis=-1).cumsum(2)
    length = s[:,0,-1]
    k = np.clip(2*p[:,0,-1,1]/np.maximum(length,3)**2,-.15,.15)
    offsets = np.array([0,.045,-.045,0])
    control = curve(s,(k[:,None]+offsets)[:,:,None])
    mapped = control.copy()
    lines,areas,junctions,graph = layers
    road = match(pose[:,:2],pose[:,2],lines,areas,junctions)[0]
    count = np.zeros(len(p),int)
    for i in np.flatnonzero((road!=0)&(length>=2)):
        lane = road[i]
        left = project(lines[lane],pose[i:i+1,:2])[-1][0]
        options = []
        for seq in paths(lane,left,graph,lengths,s[i].max()):
            line = np.vstack([lines[key] for key in seq])
            xy = route(line,left,lengths[lane],pose[i],s[i,0])
            options.append((np.linalg.norm(xy-p[i,0],axis=1).mean(),line,xy[-1]))
        chosen = []
        for _,line,end in sorted(options,key=lambda item:item[0]):
            if all(np.linalg.norm(end-old)>1 for old,_ in chosen):
                chosen.append((end,line))
            if len(chosen)==4:
                break
        count[i] = len(chosen)
        if chosen:
            for j in range(4):
                mapped[i,j] = route(chosen[j%len(chosen)][1],left,lengths[lane],pose[i],s[i,j])
    return control.astype("f"),mapped.astype("f"),count
