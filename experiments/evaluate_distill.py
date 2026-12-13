"""Compare each single student with its initial selector and a fixed ensemble."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.evaluate_bc import summary
from experiments.evaluate_consensus import checked
from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.train_distill import ALPHA, EPOCHS, load_student
from experiments.train_ppo import OUT, SEEDS, read_replay
from src.features.hdmap import read_map


def evaluate(path, seed, hybrid_only=False):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("dev")
    with np.load(OUT / "train.npz") as tr:
        for key in ("parent", "T"):
            assert set(tr[key]).isdisjoint(d[key])
    result = dict(idx=d["idx"], parent=d["parent"])
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    baselines = {"reg05":checked(OUT / f"reg_metrics_{seed}.npz", d, "reg05/"),
                 "medoid":checked(OUT / "ensemble_medoid.npz", d)}
    for name, values in baselines.items():
        result.update({name + "/" + k:v for k, v in values.items()})
    if hybrid_only:
        result.update(checked(OUT / f"distill_metrics_{seed}.npz", d))
    for name in (("hybrid",) if hybrid_only else ALPHA):
        policy = load_student(layers, d["parent"], seed, "student" if hybrid_only else name)
        trace = policy.rollout(d, "hybrid" if hybrid_only else "greedy")
        np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
        np.savez(OUT / f"{name}_dev_{seed}.npz", idx=d["idx"], trace=trace)
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
        stats["reaches_2m"] = (peak >= 2).astype(float)
        result.update({name + "/" + k:v for k, v in stats.items()})
        print(seed, name, stats["mean_error"].mean(), flush=True)
    prefix = "hybrid" if hybrid_only else "distill"
    np.savez(OUT / f"{prefix}_metrics_{seed}.npz", **result)


def aggregate():
    rows = []
    for seed in SEEDS:
        with (OUT / f"distill_train_{seed}.csv").open() as f:
            header, *records = csv.reader(f)
        assert [(r[0], int(r[1]), int(r[2])) for r in records] == [
            (m, seed, j) for m in ALPHA for j in range(1, EPOCHS + 1)]
        rows.extend(records)
    save("distill_training", " ".join(header), rows)
    summary("hybrid", ("reg05", "medoid", *ALPHA, "hybrid"),
            (("student", "logged_mix"), ("student", "reg05"), ("student", "medoid"),
             ("logged_mix", "reg05"), ("logged_mix", "medoid"),
             ("hybrid", "student"), ("hybrid", "reg05"), ("hybrid", "medoid")))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        aggregate()
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]), "--hybrid" in sys.argv[3:])
