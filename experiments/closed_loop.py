"""Six-second receding-horizon simulation on nonreactive vehicle replay."""
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.train_joint import OUT
from experiments.replay_policy import observations, Policy
from experiments.rank_candidates import folds
from src.features.hdmap import read_map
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


def main(path,seed):
    torch.set_num_threads(3)
    with np.load(OUT/"replay.npz") as z:
        warm,ts = z["poses"][:,:5],z["times"][:,:5]
        boxes,offsets,idx,drives = [z[k] for k in ("boxes","offsets","idx","parent")]
        with np.load(OUT/"dev.npz") as d:
            np.testing.assert_array_equal(d["T"][idx],z["T"])
            np.testing.assert_array_equal(folds(d["parent"])[idx],folds(drives))
            raw,actors = observations(warm,ts,boxes,offsets,range(5))
            np.testing.assert_allclose(raw,d["X"][idx],atol=1e-4)
            np.testing.assert_allclose(actors,d["A"][idx],atol=1e-5)
    print("Initial features matched",len(idx),flush=True)
    policy = Policy(read_map(path),drives,seed)
    results = {}
    for mode in ("coast","one","original","ranked"):
        result = run(policy,mode,warm,ts,boxes,offsets)
        print(seed,mode,"mean final speed",result[:,-1,3].mean(),flush=True)
        results[mode] = result
    np.savez(OUT/f"loop_{seed}.npz",idx=idx,**results)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
