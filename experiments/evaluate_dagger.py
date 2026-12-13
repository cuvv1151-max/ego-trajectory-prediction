"""Development comparison of DAgger with continued training on recorded states."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.evaluate_bc import summary
from experiments.evaluate_consensus import checked
from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.train_dagger import ROUNDS, HEADER
from experiments.train_distill import Student
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from src.features.hdmap import read_map
from src.models.lead_policy import LeadActorCritic

METHODS = ("student", "medoid", "repeat_r2", "dagger_r1", "dagger_r2", "late_r2")


def evaluate(path, seed, late_only=False):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("dev")
    with np.load(OUT / "train.npz") as tr:
        for key in ("parent", "T"):
            assert set(tr[key]).isdisjoint(d[key])
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    result = dict(idx=d["idx"], parent=d["parent"])
    base = checked(OUT / f"distill_metrics_{seed}.npz", d)
    result.update({k:v for k, v in base.items() if k.startswith(("student/", "medoid/"))})
    if late_only:
        result.update(checked(OUT / f"dagger_metrics_{seed}.npz", d))
    for name in (("late_r2",) if late_only else METHODS[2:]):
        pack = torch.load(OUT / f"{name}_{seed}.pt", weights_only=True, map_location="cpu")
        assert (pack["seed"], pack["digest"]) == (seed, verified())
        assert name == "{}_r{}".format(pack["method"], pack["round"])
        net = LeadActorCritic(pack["width"])
        net.load_state_dict(pack["state"])
        policy = Student(layers, d["parent"], seed, net.eval(), "ppo_v3")
        trace = policy.rollout(d, "greedy")
        np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
        np.savez(OUT / f"{name}_dev_{seed}.npz", idx=d["idx"], trace=trace)
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
        stats["reaches_2m"] = (peak >= 2).astype(float)
        result.update({name + "/" + k:v for k, v in stats.items()})
        print(seed, name, stats["mean_error"].mean(), flush=True)
    np.savez(OUT / f"dagger_metrics_{seed}.npz", **result)


def aggregate():
    rows = []
    for seed in SEEDS:
        with (OUT / f"dagger_training_{seed}.csv").open() as f:
            header, *records = csv.reader(f)
        assert header == HEADER.split()
        assert [(int(r[0]), r[1], int(r[2])) for r in records] == [
            (seed, key, j) for j in range(1, ROUNDS + 1) for key in ("dagger", "repeat")]
        rows.extend(records)
        with (OUT / f"late_training_{seed}.csv").open() as f:
            header, *late = csv.reader(f)
        assert header == HEADER.split()
        assert [(int(r[0]), r[1], int(r[2])) for r in late] == [(seed, "late", 1), (seed, "late", 2)]
        rows.extend(late)
    save("dagger_training", HEADER, rows)
    pairs = [("dagger_r2", ref) for ref in METHODS[:-2]]
    pairs += [("late_r2", ref) for ref in ("student", "dagger_r2", "medoid")]
    summary("dagger", METHODS, pairs + [("dagger_r1", "student"), ("repeat_r2", "student")])


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        aggregate()
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]), "--late-only" in sys.argv[3:])
