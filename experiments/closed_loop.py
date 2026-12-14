"""Six-second receding-horizon simulation on nonreactive vehicle replay."""
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.train_joint import OUT
from experiments.replay_policy import Policy
from src.features.observations import observations
from experiments.rank_candidates import folds
from src.features.hdmap import read_map
from src.simulation.replay import run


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
