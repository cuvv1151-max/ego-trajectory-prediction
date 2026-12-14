"""Boston start gate. Train on observed histories, freeze before replay."""
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.history5 import (DIR, TRAIN, SEEDS, METRICS, digest, load, run,
    stats, history, context, read_map, lengths_of, observations, History5)
from experiments.evaluate_progress import groups

FEATURES = ("speed", "previous", "stop_seconds", "accel", "recent_accel",
            "lead", "gap", "lateral", "pair", "relative", "lead_speed", "moving",
            "trend_valid", "trend")


def features(raw):
    dt = raw[:, 8:12]
    xy = np.concatenate([raw[:, :8].reshape(-1, 4, 2), np.zeros((len(raw), 1, 2))], 1)
    v = np.diff(xy, axis=1)/dt[:, :, None]
    speed = np.linalg.norm(v, axis=2)
    stopped = np.cumprod((speed < .5)[:, ::-1], axis=1)[:, ::-1]
    duration = (stopped*dt).sum(1)
    pair = raw[:, 15]
    lead_speed = (raw[:, 16]+v[:, -1, 0])*pair
    return np.column_stack([speed[:, -1], speed[:, -2], duration, raw[:, 18],
        (v[:, -1, 0]-v[:, -2, 0])*2/dt[:, -2:].sum(1), raw[:, 12], raw[:, 13],
        abs(raw[:, 14]), pair, raw[:, 16], lead_speed, lead_speed > .5, raw[:, 19], raw[:, 20]])


def design(x, mu, sd):
    return np.c_[np.ones(len(x)), np.clip((x-mu)/sd, -5, 5)]


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -40, 40)))


def fit(x, y):
    mu, sd = x.mean(0), x.std(0).clip(.001)
    a = design(x, mu, sd)
    b = np.zeros(a.shape[1])
    reg = np.diag([0]+[5]*len(mu))
    for _ in range(30):
        p = sigmoid(a@b)
        h = a.T @ (a*(p*(1-p))[:, None]) + reg
        b -= np.linalg.solve(h, a.T@(p-y)+reg@b)
    score = sigmoid(a@b)
    return mu, sd, b, np.quantile(score[y == 0], [.98, .995], method="higher")


def prepare():
    rows, targets = [], []
    drives = set()
    for part in TRAIN:
        d = load(part)
        assert drives.isdisjoint(d["parent"])
        drives.update(d["parent"])
        g = groups(d)
        use = g["start"] | g["hold"]
        raw, _ = observations(d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"], range(5))
        rows.append(features(raw)[use])
        targets.append(g["start"][use].astype(float))
    x, y = np.vstack(rows), np.concatenate(targets)
    print("train starts/holds", int(y.sum()), int(len(y)-y.sum()), flush=True)
    out = dict(split=digest(), drives=sorted(drives), x=x, y=y)
    for name, n in (("ego", 5), ("lead", len(FEATURES))):
        for key, value in zip(("mu", "sd", "b", "cut"), fit(x[:, :n], y)):
            out[name+key] = value
        print(name, out[name+"cut"], flush=True)
    np.savez(DIR/"h55_gate.npz", **out)


def scores(x, gate, name):
    mu = gate[name+"mu"]
    return sigmoid(design(x[:, :len(mu)], mu, gate[name+"sd"]) @ gate[name+"b"])


def choose(x, gate, name, level=0):
    return (x[:, 0] < .5) & (scores(x, gate, name) > gate[name+"cut"][level])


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
            ck = torch.load(DIR/f"{prefix}_{seed}.pt", weights_only=True, map_location="cpu")
            assert (ck["seed"], ck["mode"], ck["split"], ck.get("scale_kind","quadratic")) == (
                seed, "fusion", digest(), kind)
            model = History5("transformer", kind)
            model.load_state_dict(ck["state"])
            self.models.append(model.eval())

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
