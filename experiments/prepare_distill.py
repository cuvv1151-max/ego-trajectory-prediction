"""Training-only medoid targets in the same local frame as student candidates."""
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.train_bc import histories
from experiments.ensemble_replay import Ensemble
from experiments.replay_policy import observations
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from src.features.hdmap import read_map
from src.models.consensus import combine


def logged_xy(times, poses, anchor):
    pose = poses[:, anchor]
    grid = times[:, anchor, None] + .5 * np.arange(1, 7)
    assert np.all(grid[:, -1] <= times[:, -1] + .09)
    world = np.array([np.column_stack([np.interp(g, t, xy[:, j]) for j in range(2)])
                      for g, t, xy in zip(grid, times, poses)])
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    rot = np.stack([c, -s, s, c], axis=1).reshape(-1, 2, 2)
    return (world - pose[:, None, :2]) @ rot


@torch.no_grad()
def prepare(path):
    torch.set_num_threads(3)
    d = read_replay("train")
    ensemble = Ensemble(read_map(path), d["parent"])
    records = {s:[] for s in SEEDS}
    for ids in histories():
        pose = d["poses"][:, ids]
        x, actors = observations(pose, d["times"][:, ids], d["boxes"], d["offsets"], ids)
        plans, features = [], []
        for policy in ensemble.members:
            pred, prior, obs = policy.encode_candidates(pose[:, -1], x, actors)
            dist, _ = policy.model(obs, prior)
            plans.append(pred[torch.arange(len(x)), dist.logits.argmax(1)].numpy())
            features.append((obs, prior, pred))
        teacher = torch.from_numpy(combine(np.stack(plans, 1), "medoid"))
        truth = torch.from_numpy(logged_xy(d["times"], d["poses"], ids[-1])).float()
        for seed, item in zip(SEEDS, features):
            records[seed].append((*item, teacher, truth))
        print(ids[-1], len(x), flush=True)
    for seed, batches in records.items():
        arrays = [torch.cat(items) for items in zip(*batches)]
        torch.save(dict(seed=seed, digest=verified(), data=arrays,
                        idx=torch.as_tensor(d["idx"]).long()), OUT / f"distill_data_{seed}.pt")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
