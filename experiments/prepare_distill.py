"""Training-only medoid targets in the same local frame as student candidates."""
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.train_bc import histories
from experiments.ensemble_replay import Ensemble
from src.datasets.replay import logged_xy
from src.features.observations import observations
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from src.features.hdmap import read_map
from src.models.consensus import combine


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
