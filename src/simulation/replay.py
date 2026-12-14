"""Six seconds of nonreactive replay with a new plan every five ticks."""
import numpy as np

from src.features.observations import observations
from src.models.bicycle import DT, step, pursuit, world_plan


def run(policy, mode, warm, ts, boxes, offsets, lead_hook=None):
    n = len(warm)
    history = warm.copy()
    times = ts.copy()
    frames = list(range(5))
    v = np.linalg.norm(history[:,-1,:2]-history[:,-2,:2],axis=1)/(-ts[:,-2])
    state = np.column_stack([warm[:,-1],v,np.zeros((n,2))])
    trace = [state]
    for tick in range(60):
        if tick%5==0:
            if tick:
                history = np.concatenate([history[:,1:],state[:,None,:3]],1)
                times = np.column_stack([times[:,1:],np.full(n,tick*DT)])
                frames = frames[1:]+[4+tick]
            if mode!="coast":
                raw,actors = observations(history,times,boxes,offsets,frames)
                if lead_hook is not None:
                    lead_hook(raw,history,times,boxes,offsets,frames)
                local = policy.plan(mode,state[:,:3],raw,actors)
                plan = world_plan(state[:,:3],local)
        command = np.zeros((n,2)) if mode=="coast" else pursuit(state,plan,(tick%5)*DT)
        state = step(state,command)
        trace.append(state)
    result = np.stack(trace,axis=1)
    assert np.isfinite(result).all()
    return result
