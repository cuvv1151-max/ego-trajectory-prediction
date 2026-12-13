"""Development-only six-second replay of original, BC, PPO V3 and BC + PPO."""
import sys
from pathlib import Path
import numpy as np
import torch

from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.evaluate_temporal import paired
from experiments.train_bc import EPOCHS
from experiments.train_ppo import OUT, SEEDS, Selector, read_replay, verified
from src.features.hdmap import read_map
from src.models.lead_policy import LeadActorCritic

METHODS = ("original", "ppo_v3", "bc", "bc_ppo")


def replay(path, seed, regularized=False):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("dev")
    with np.load(OUT / "train.npz") as tr:
        for key in ("parent", "T"):
            assert set(tr[key]).isdisjoint(d[key])
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    result = dict(idx=d["idx"], parent=d["parent"])
    methods = METHODS
    prefix = "bc"
    if regularized:
        from experiments.train_regularized import WEIGHTS
        methods = tuple(WEIGHTS)
        prefix = "reg"
        with np.load(OUT / f"bc_metrics_{seed}.npz") as base:
            for key in ("idx", "parent"):
                np.testing.assert_array_equal(base[key], d[key])
            result.update({k:base[k] for k in base if k.startswith(("bc/", "bc_ppo/"))})
    for name in methods:
        if name in ("original", "ppo_v3"):
            source = "loop" if name == "original" else "ppo_v3_dev"
            with np.load(OUT / f"{source}_{seed}.npz") as z:
                np.testing.assert_array_equal(d["idx"], z["idx"])
                trace = z["original" if name == "original" else "trace"]
        else:
            pack = torch.load(OUT / f"{name}_{seed}.pt", weights_only=True, map_location="cpu")
            assert (pack["seed"], pack["digest"], pack["epochs"]) == (seed, verified(), EPOCHS)
            assert pack["updates"] == (0 if name == "bc" else 6)
            if regularized:
                assert pack["bc_weight"] == WEIGHTS[name]
            model = LeadActorCritic(pack["width"])
            model.load_state_dict(pack["state"])
            policy = Selector(layers, d["parent"], seed, model.eval(), "ppo_v3")
            trace = policy.rollout(d, "greedy")
            np.savez(OUT / f"{name}_dev_{seed}.npz", idx=d["idx"], trace=trace)
        np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
        stats["reaches_2m"] = (peak >= 2).astype(float)
        for key, value in stats.items():
            result[name + "/" + key] = value
        print(seed, name, flush=True)
    np.savez(OUT / f"{prefix}_metrics_{seed}.npz", **result)


COMPARISONS = (("bc", "original"), ("bc", "ppo_v3"), ("bc_ppo", "bc"),
               ("bc_ppo", "ppo_v3"), ("bc_ppo", "original"))


def summary(prefix="bc", methods=METHODS, comparisons=COMPARISONS, part="dev"):
    d = read_replay(part)
    masks, drives = groups(d), d["parent"]
    runs = {m:{} for m in methods}
    for seed in SEEDS:
        with np.load(OUT / f"{prefix}_metrics_{seed}.npz") as z:
            for key in ("idx", "parent"):
                np.testing.assert_array_equal(z[key], d[key])
            for name in methods:
                runs[name][seed] = {k.split("/")[1]:z[k] for k in z if k.startswith(name + "/")}
    scores, pairs = [], []
    for name, r in runs.items():
        r["mean"] = {k:np.mean([m[k] for m in r.values()], 0) for k in r[SEEDS[0]]}
        for seed, metrics in r.items():
            for group, g in masks.items():
                for k, v in metrics.items():
                    scores.append([name, seed, group, k, g.sum(), len(set(drives[g])), v[g].mean()])
    for method, ref in comparisons:
        for group, g in masks.items():
            for k, v in runs[method]["mean"].items():
                delta = v[g] - runs[ref]["mean"][k][g]
                pairs.append([method, ref, group, k, *paired(delta, drives[g])])
    save(prefix + "_scores", "model seed subset metric episodes drives value", scores)
    save(prefix + "_paired", "model reference subset metric delta low high drives_lower", pairs)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        replay(Path(sys.argv[1]), int(sys.argv[2]))
