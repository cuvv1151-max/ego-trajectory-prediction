"""Replay low-speed adaptations with causal map and signal observations."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from experiments.evaluate_bc import summary
from experiments.evaluate_consensus import checked
from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.train_distill import blend, load_student
from experiments.train_mined import MODES
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from experiments.closed_loop import run
from src.features.hdmap import read_map
from src.features.signals import SignalContext
from src.models.mined_policy import LowSpeedHead, design


class Policy:
    def __init__(self, student, head, lights):
        self.student, self.head, self.lights = student, head, lights
        self.tick = 0

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        pred, prior, obs = self.student.encode_candidates(pose, raw, actors)
        scores = self.student.model(obs, prior)[0].logits
        feat = torch.from_numpy(self.lights.features(pose, self.tick))
        self.tick += 1
        logits = self.head(scores, design(obs, pred, feat))
        return blend(pred, logits.softmax(1)).numpy()


def evaluate(path, seed, modes=MODES, prefix="mining", training="mined_events.npz",
             source="signal", references=("student", "light")):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("dev")
    with np.load(OUT / training) as z:
        for k in ("parent", "T"):
            assert set(z[k]).isdisjoint(d[k])
    layers = read_map(path)
    student = load_student(layers, d["parent"], seed, "student")
    lights = SignalContext(path, layers, OUT / "signals_dev.npz", d)
    result = dict(idx=d["idx"], parent=d["parent"])
    for ref in references:
        base = checked(OUT / f"{source}_metrics_{seed}.npz", d, ref+"/")
        result.update({ref + "/" + k:v for k,v in base.items()})
    rings = list(layers[1].values()) + layers[2]
    for mode in modes:
        pack = torch.load(OUT / f"{mode}_{seed}.pt", weights_only=True, map_location="cpu")
        assert (pack["method"], pack["seed"], pack["digest"]) == (mode, seed, verified())
        head = LowSpeedHead()
        head.load_state_dict(pack["state"])
        policy = Policy(student, head.eval(), lights)
        trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        assert policy.tick == 12
        np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
        np.savez(OUT / f"{mode}_dev_{seed}.npz", idx=d["idx"], trace=trace)
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        stats["reaches_2m"] = (np.linalg.norm(pose[:, :, :2]-pose[:, :1, :2], axis=2).max(1)>=2).astype(float)
        result.update({mode + "/" + k:v for k,v in stats.items()})
        print(mode, seed, stats["mean_error"].mean(), flush=True)
    np.savez(OUT / f"{prefix}_metrics_{seed}.npz", **result)


def aggregate():
    rows = []
    for s in SEEDS:
        with (OUT / f"mining_fit_{s}.csv").open() as f:
            header, *records = csv.reader(f)
        assert len(records) == 28
        rows.extend(records)
    save("mining_training", " ".join(header), rows)
    summary("mining", ("student", "light", *MODES),
            [(m, ref) for m in MODES for ref in ("student", "light")] + [("hard_hold", "mined")])


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        aggregate()
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]))
