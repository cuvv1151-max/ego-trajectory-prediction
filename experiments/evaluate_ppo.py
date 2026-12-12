"""Lock final weights and compare greedy PPO with the existing loop baselines."""
import sys
import csv
from pathlib import Path
import numpy as np
import torch
from experiments.train_ppo import Selector, read_replay, rewards, OUT, SEEDS, verified
from experiments.evaluate_loop import measure, align
from experiments.evaluate_multimodal import save
from experiments.evaluate_temporal import paired
from src.features.hdmap import read_map
from src.models.ppo import ActorCritic


def evaluate(path):
    torch.set_num_threads(3)
    d = read_replay("dev")
    drives = d["parent"]
    with np.load(OUT/"ppo_train.npz") as train:
        assert set(train["parent"]).isdisjoint(drives)
        assert set(train["T"]).isdisjoint(d["T"])
    packs = [torch.load(OUT/f"ppo_{s}.pt",weights_only=True,map_location="cpu") for s in SEEDS]
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    runs = {}
    with Path("results/loop_scores.csv").open() as f:
        ref = {(r["model"],r["seed"],r["metric"]):float(r["value"]) for r in csv.DictReader(f)}
    for seed,pack in zip(SEEDS,packs):
        assert (pack["digest"],pack["seed"],pack["updates"])==(verified(),seed,6)
        model = ActorCritic(pack["width"])
        model.load_state_dict(pack["state"])
        selector = Selector(layers,drives,seed,model.eval())
        trace = selector.rollout(d,"greedy")
        np.savez(OUT/f"ppo_dev_{seed}.npz",idx=d["idx"],trace=trace)
        with np.load(OUT/f"loop_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"],d["idx"])
            for name in ("original","one","ranked","ppo"):
                traj = trace if name=="ppo" else z[name]
                pose = align(traj,d["times"][:,4:])
                metrics = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],rings,traj)
                if name!="ppo":
                    for k,v in metrics.items():
                        np.testing.assert_allclose(v.mean(),ref[name,str(seed),k],atol=1e-8)
                metrics["return"] = rewards(traj,d,rings).sum(0).numpy().astype(float)
                runs.setdefault(name,{})[seed] = metrics
        print(seed,{k:round(v.mean().item(),5) for k,v in runs["ppo"][seed].items()},flush=True)
    scores,comparisons = [],[]
    for name,r in runs.items():
        r["mean"] = {k:np.mean([m[k] for m in r.values()],0) for k in r[SEEDS[0]]}
        for seed,vals in r.items():
            for metric,data in vals.items():
                scores.append([name,seed,metric,len(data),len(set(drives)),data.mean()])
    for name in ("original","one","ranked"):
        for k,v in runs["ppo"]["mean"].items():
            comparisons.append([name,k,*paired(v-runs[name]["mean"][k],drives)])
    save("ppo_scores","model seed metric episodes drives value",scores)
    save("ppo_paired","reference metric ppo_minus_ref low high drives_lower",comparisons)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
