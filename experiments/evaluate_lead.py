"""Paired V1/V3 greedy replay. Run each split after fixing all checkpoints."""
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate_loop import measure, align
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.evaluate_temporal import paired
from experiments.train_ppo import Selector, read_replay, OUT, SEEDS, verified
from src.features.hdmap import read_map
from src.models.lead_policy import LeadActorCritic
from src.models.ppo import ActorCritic


def replay(path, part):
    if part not in ("dev", "test"):
        raise ValueError(part)
    torch.set_num_threads(3)
    d = read_replay(part)
    drives = d["parent"]
    for other in (["train", "dev"] if part == "test" else ["train"]):
        with np.load(OUT / f"{other}.npz") as z:
            assert set(z["parent"]).isdisjoint(drives)
            assert set(z["T"]).isdisjoint(d["T"])
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    runs = {}
    masks = groups(d)
    print(part, len(set(drives)), {k:int(v.sum()) for k,v in masks.items()}, flush=True)
    for seed in SEEDS:
        for name, cls in (("ppo", ActorCritic), ("ppo_v3", LeadActorCritic)):
            if name == "ppo" and part == "dev":
                with np.load(OUT / f"ppo_dev_{seed}.npz") as z:
                    np.testing.assert_array_equal(d["idx"], z["idx"])
                    trace = z["trace"]
            else:
                pack = torch.load(OUT / f"{name}_{seed}.pt", weights_only=True, map_location="cpu")
                assert (pack["seed"], pack["updates"], pack["digest"]) == (seed, 6, verified())
                assert pack.get("progress_weight", .05 if name == "ppo" else None) == .05
                model = cls(pack["width"])
                model.load_state_dict(pack["state"])
                policy = Selector(layers, drives, seed, model.eval(), name)
                trace = policy.rollout(d, "greedy")
                np.savez(OUT / f"{name}_{part}_{seed}.npz", idx=d["idx"], trace=trace)
            np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
            pose = align(trace, d["times"][:, 4:])
            vals = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
            peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
            vals["reaches_2m"] = (peak >= 2).astype(float)
            runs.setdefault(name, {})[seed] = vals
            print(part, seed, name, "done", flush=True)
    scores, pairs = [], []
    for name, r in runs.items():
        r["mean"] = {k:np.mean([m[k] for m in r.values()], 0) for k in r[SEEDS[0]]}
        for seed, metrics in r.items():
            for group, g in masks.items():
                for k, v in metrics.items():
                    scores.append([name, seed, group, k, g.sum(), len(set(drives[g])), v[g].mean()])
    for group, g in masks.items():
        for k, v in runs["ppo_v3"]["mean"].items():
            delta = v[g] - runs["ppo"]["mean"][k][g]
            pairs.append([group, k, *paired(delta, drives[g])])
    prefix = "ppo_v3_" + part
    save(prefix + "_scores", "model seed subset metric episodes drives value", scores)
    save(prefix + "_paired", "subset metric delta low high drives_lower", pairs)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), sys.argv[2])
