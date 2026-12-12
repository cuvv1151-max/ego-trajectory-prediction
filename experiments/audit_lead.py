"""Post-hoc diagnostic. Stratify by filtered lead availability at decision zero."""
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate_loop import align
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.replay_policy import Policy, observations
from experiments.train_ppo import OUT, SEEDS, read_replay
from src.features.hdmap import read_map


def audit(path):
    torch.set_num_threads(3)
    layers = read_map(path)
    rows = []
    for part in ("dev", "test"):
        d = read_replay(part)
        masks = groups(d)
        warm = d["poses"][:, :5]
        raw, actors = observations(warm, d["times"][:, :5], d["boxes"], d["offsets"], range(5))
        policy = Policy(layers, d["parent"], SEEDS[0], load_rankers=False)
        _, _, x, _, _ = policy.candidates("multi", warm[:, 4], raw, actors)
        x = x.numpy()
        valid = (x[:, 12] > 0) & (x[:, 15] > 0)
        moving = (x[:, 16] - x[:, 6] / x[:, 11]) > .5
        bins = {"unavailable":~valid, "forward":valid & moving, "other":valid & ~moving}
        rates = {}
        for name in ("ppo", "ppo_v3"):
            events = []
            for seed in SEEDS:
                with np.load(OUT / f"{name}_{part}_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["idx"], d["idx"])
                    xy = align(z["trace"], d["times"][:, 4:])[:, :, :2]
                events.append(np.linalg.norm(xy - xy[:, :1], axis=2).max(1) >= 2)
            rates[name] = np.mean(events, axis=0)
        for group in ("start", "hold"):
            for label, b in bins.items():
                g = masks[group] & b
                if g.any():
                    rows.append([part, group, label, g.sum(), len(set(d["parent"][g])),
                                 rates["ppo"][g].mean(), rates["ppo_v3"][g].mean()])
    save("ppo_v3_lead", "split subset lead_at_t0 episodes drives v1_reaches_2m v3_reaches_2m", rows)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
