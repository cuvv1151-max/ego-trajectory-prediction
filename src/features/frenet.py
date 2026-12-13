"""Matched Cartesian and lane-relative context for corridor proposals."""
import numpy as np
from src.features.corridor import fill

MODES = ("cartesian","frenet")


def axes(yaw):
    return np.array([np.cos(yaw),np.sin(yaw)])


def features(history, times, gap, ego, lead, track, successor):
    # Match stores the projected tangent minus vehicle yaw.
    yaw = history[-1,2]
    rel = track[0,1:3]-history[-1,:2]
    dt = np.diff(times[-3:])[::-1]
    ego_v = (history[-1,:2]-history[-2,:2])/dt[0]
    velocity = -np.diff(track[:3,1:3],axis=0)/dt[:,None]
    out = []
    for road in (False,True):
        e = axes(yaw+ego[2] if road else yaw)
        l = axes(track[0,3]+lead[2] if road else yaw)
        longitudinal = gap if road else rel@e
        lateral = lead[1]-ego[1] if road else rel@np.array([-e[1],e[0]])
        speed = ego_v@e
        now,prev = velocity@l
        out.append([1.,longitudinal/20,lateral/2,abs(lateral)/2,speed/10,
                    (speed-now)/5,now/10,(prev-now)/2,abs(ego[3])*20,float(successor)])
    return np.clip(out,-3,3)


def context(raw,history,times,boxes,offsets,frames,layers):
    out = np.zeros((len(raw),2,10),np.float32)
    def record(i,gap,ego,lead,track,successor):
        out[i] = features(history[i],times[i],gap,ego,lead,track,successor)
    # fill may replace a provisional candidate with a closer one.
    info = fill(raw.copy(),history,times,boxes,offsets,frames,layers,selected=record)
    assert np.array_equal(info[:,0]>0,out[:,0,0]>0) and np.isfinite(out).all()
    return out
