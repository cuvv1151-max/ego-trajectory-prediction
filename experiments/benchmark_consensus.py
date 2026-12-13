"""CPU plan-call timing on a fixed subset of logged training states."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from experiments.ensemble_replay import Ensemble
from experiments.evaluate_multimodal import save
from experiments.replay_policy import observations
from experiments.train_ppo import read_replay
from src.features.hdmap import read_map


def benchmark(path, distill=False):
    torch.set_num_threads(3)
    d = read_replay("train")
    n = 32
    poses = d["poses"][:n, :5]
    raw, actors = observations(poses, d["times"][:n, :5], d["boxes"], d["offsets"], range(5))
    args = poses[:, -1], raw, actors
    layers = read_map(path)
    policy = Ensemble(layers, d["parent"][:n])
    calls = {"single17": lambda: policy.members[0].plan("greedy", *args),
             "medoid": lambda: policy.plan("medoid", *args),
             "mean": lambda: policy.plan("mean", *args)}
    if distill:
        from experiments.train_distill import load_student
        student = load_student(layers, d["parent"][:n], 17, "student")
        del calls["mean"]
        calls["student17"] = lambda: student.plan("greedy", *args)
        calls["hybrid17"] = lambda: student.plan("hybrid", *args)
    samples = {k:[] for k in calls}
    for i in range(33):
        names = list(calls)
        for key in names[i%len(names):] + names[:i%len(names)]:
            start = perf_counter()
            plan = calls[key]()
            ms = (perf_counter() - start) * 1000
            assert plan.shape == (n, 6, 2) and np.isfinite(plan).all()
            if i >= 3:
                samples[key].append(ms)
    rows = [[key, n, len(v), *np.percentile(v, [50, 95])] for key, v in samples.items()]
    print(rows)
    save("distill_timing" if distill else "ensemble_timing", "model batch repeats median_ms p95_ms", rows)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]), "--distill" in sys.argv[2:])
