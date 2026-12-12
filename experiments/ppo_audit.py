"""Post-hoc progress decomposition using a six-second recorded horizon."""
import numpy as np
from experiments.evaluate_loop import align
from experiments.train_joint import OUT, SEEDS
from experiments.evaluate_multimodal import save


def main():
    with np.load(OUT/"replay.npz") as z:
        ids = z["idx"]
        times = z["times"][:,4:]
        truth = z["poses"][:,4:,:2]
        start_speed = np.linalg.norm(truth[:,0]-z["poses"][:,3,:2],axis=1)/(-z["times"][:,3])
    peak = np.linalg.norm(truth-truth[:,:1],axis=2).max(1)
    low = start_speed<.5
    groups = dict(start=low&(peak>=2),hold=low&(peak<=.5),
                  creep=low&(peak>.5)&(peak<2),moving=~low)
    assert np.all(np.sum(list(groups.values()),axis=0)==1)
    arc = np.linalg.norm(np.diff(truth,axis=1),axis=2).cumsum(1)
    arc = np.column_stack([np.zeros(len(arc)),arc])
    stats = {}
    for seed in SEEDS:
        with np.load(OUT/f"loop_{seed}.npz") as b, np.load(OUT/f"ppo_dev_{seed}.npz") as p:
            for run in (b,p):
                np.testing.assert_array_equal(ids,run["idx"])
            for model in ("original","ranked","ppo"):
                trace = p["trace"] if model=="ppo" else b[model]
                xy = align(trace,times)[:,:,:2]
                end = np.linalg.norm(xy[:,-1:]-truth,axis=2).argmin(1)
                progress = arc[np.arange(len(end)),end]
                excursion = np.linalg.norm(xy-xy[:,:1],axis=2).max(1)
                stats.setdefault(model,[]).append(np.stack([progress,excursion>=2,excursion<=.5],1))
    out = []
    ref = np.mean(stats["ranked"],0)
    for model,data in stats.items():
        values = np.mean(data,0)
        for group,mask in groups.items():
            share = (values[mask,0]-ref[mask,0]).sum()/len(peak)
            out.append([model,group,mask.sum(),*values[mask].mean(0),share])
            print(model,group,mask.sum(),np.round(values[mask].mean(0),4),round(share,5))
    save("ppo_audit","model group episodes progress reaches_2m stays_within_0.5m contribution_vs_ranked",out)


if __name__=="__main__":
    main()
