"""Closed-loop consensus of three frozen BC-regularized selectors."""
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.closed_loop import run
from experiments.evaluate_loop import align, measure
from experiments.train_ppo import OUT, SEEDS, Selector, read_replay, verified
from src.features.hdmap import read_map
from src.models.lead_policy import LeadActorCritic
from src.models.consensus import combine


class Ensemble:
    def __init__(self, layers, drives):
        self.members = []
        for seed in SEEDS:
            pack = torch.load(OUT / f"reg05_{seed}.pt", weights_only=True, map_location="cpu")
            assert (pack["seed"], pack["digest"], pack["updates"], pack["bc_weight"]) == (
                seed, verified(), 6, .5)
            model = LeadActorCritic(pack["width"])
            model.load_state_dict(pack["state"])
            self.members.append(Selector(layers, drives, seed, model.eval(), "ppo_v3"))

    def plan(self, mode, pose, raw, actors):
        plans = [member.plan("greedy", pose, raw, actors) for member in self.members]
        return combine(np.stack(plans, axis=1), mode)


def evaluate(path, mode):
    if mode not in ("medoid", "mean"):
        raise ValueError(mode)
    torch.set_num_threads(3)
    d = read_replay("dev")
    with np.load(OUT / "train.npz") as tr:
        for key in ("T", "parent"):
            assert set(d[key]).isdisjoint(tr[key])
    layers = read_map(path)
    policy = Ensemble(layers, d["parent"])
    trace = run(policy, mode, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
    pose = align(trace, d["times"][:, 4:])
    rings = list(layers[1].values()) + layers[2]
    metrics = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
    peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
    metrics["reaches_2m"] = (peak >= 2).astype(float)
    np.savez(OUT / f"ensemble_{mode}.npz", idx=d["idx"], parent=d["parent"], trace=trace, **metrics)
    print(mode, len(pose), {k:round(float(v.mean()), 5) for k, v in metrics.items()})


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[2])
