"""Boston start gate. Train on observed histories, freeze before replay."""
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.history5 import (DIR, TRAIN, SEEDS, METRICS, digest, load,
    history, context, read_map, lengths_of, History5)
from src.features.start import FEATURES, features, initial_features
from src.models.start_gate import design, sigmoid, fit, scores, choose
from src.evaluation.replay import groups, stats
from src.features.observations import observations
from src.models.checkpoints import load_model
from src.simulation.replay import run


def prepare():
    rows, targets = [], []
    drives = set()
    for part in TRAIN:
        d = load(part)
        assert drives.isdisjoint(d["parent"])
        drives.update(d["parent"])
        g = groups(d)
        use = g["start"] | g["hold"]
        rows.append(initial_features(d)[use])
        targets.append(g["start"][use].astype(float))
    x, y = np.vstack(rows), np.concatenate(targets)
    print("train starts/holds", int(y.sum()), int(len(y)-y.sum()), flush=True)
    out = dict(split=digest(), drives=sorted(drives), x=x, y=y)
    for name, n in (("ego", 5), ("lead", len(FEATURES))):
        for key, value in zip(("mu", "sd", "b", "cut"), fit(x[:, :n], y)):
            out[name+key] = value
        print(name, out[name+"cut"], flush=True)
    np.savez(DIR/"h55_gate.npz", **out)


def inputs():
    with np.load(DIR/"h55_gate.npz") as a:
        gate = dict(a)
    d = load("dev")
    assert gate["split"].item() == digest() and set(gate["drives"]).isdisjoint(d["parent"])
    return gate, d


class Dynamic:
    def __init__(self, gate, seed, path, name):
        self.gate, self.name = gate, name
        self.layers = read_map(path)
        self.lengths = lengths_of(self.layers[0])
        self.active = []
        self.models = []
        for kind, prefix in (("quadratic", "h5_fusion"), ("linear", "h54_linear")):
            model = load_model(
                History5("transformer", kind), DIR / f"{prefix}_{seed}.pt",
                seed=seed, split=digest(), mode="fusion", scale_kind=kind,
            )
            self.models.append(model)

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        seq, prior = history(raw)
        ctx = context(raw, actors, pose, prior, self.layers, self.lengths)
        active = choose(features(raw), self.gate, self.name)
        self.active.append(active)
        a, b = [net(seq, prior, ctx)[0].numpy() for net in self.models]
        return np.where(active[:, None, None], b, a)


def evaluate(seed, path, name):
    assert seed in SEEDS and name in ("ego", "lead")
    gate, d = inputs()
    policy = Dynamic(gate, seed, path, name)
    trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
    layers = policy.layers
    values = stats(trace, d, list(layers[1].values())+layers[2])
    assert len(policy.active) == 12
    np.savez(DIR/f"h55_{name}_{seed}.npz", split=digest(), seed=seed, mode=name,
             T=d["T"], active=np.stack(policy.active), cut=gate[name+"cut"], b=gate[name+"b"],
             **{k: values[k] for k in METRICS})
    print(seed, name, values["mean_error"].mean(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "prepare":
        prepare()
    else:
        for name in ("ego", "lead"):
            evaluate(int(sys.argv[2]), Path(sys.argv[1]), name)
