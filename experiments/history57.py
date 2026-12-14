"""Train a longitudinal start expert; freeze gate, lateral plan and tracking."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.history55 import (DIR, TRAIN, SEEDS, METRICS, Dynamic, digest, load,
    inputs, observations, features, groups, run, stats)
from experiments.prepare_distill import logged_xy

MODES = ("base", "mean", "expert", "weighted")


def onset(x):
    """First half-second interval with mean forward speed >=0.5 m/s, else bin 6."""
    moving = torch.diff(x, dim=1, prepend=torch.zeros_like(x[:, :1])) >= .25
    return torch.where(moving.any(1), moving.long().argmax(1), 6)


def integrate(speed, accel):
    dv = accel*.5
    return ((speed[:, None]+dv.cumsum(1)-.5*dv)*.5).cumsum(1)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(14,32), nn.SiLU(), nn.Linear(32,32), nn.SiLU())
        self.head = nn.Linear(32,14)
        self.register_buffer("mu", torch.zeros(14))
        self.register_buffer("sd", torch.ones(14))
        self.register_buffer("template", torch.zeros(6))

    def forward(self, x):
        out = self.head(self.body(((x-self.mu)/self.sd).clamp(-5,5)))
        timing = out[:, 1:8]
        ready = timing.softmax(1)[:, :6].cumsum(1)
        accel = ready*2.5*out[:, 8:].sigmoid()
        return integrate(x[:, 0], accel), out[:, 0], timing


def prepare():
    rows, labels, paths, drives = [], [], [], set()
    for part in TRAIN:
        d = load(part)
        assert drives.isdisjoint(d["parent"])
        drives.update(d["parent"])
        raw, _ = observations(d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"], range(5))
        g = groups(d)
        low = ~g["moving"]
        rows.append(features(raw)[low])
        labels.append(g["start"][low])
        paths.append(logged_xy(d["times"][low], d["poses"][low], 4)[:, :, 0])
    x, y, path = np.vstack(rows), np.concatenate(labels), np.vstack(paths)
    assert (x[:, 0] < .5).all()
    np.savez(DIR/"h57_train.npz", split=digest(), drives=sorted(drives), x=x, y=y, path=path)
    print("low, starts, late starts", len(y), y.sum(), (onset(torch.tensor(path[y]))==6).sum().item())


def fit(seed, gate):
    with np.load(DIR/"h57_train.npz") as a:
        assert a["split"].item() == digest()
        np.testing.assert_array_equal(a["drives"], gate["drives"])
        x, y, path = [torch.tensor(a[k], dtype=torch.float32) for k in ("x","y","path")]
    net = train_expert(seed, x, y, path)
    torch.save(dict(seed=seed, split=digest(), state=net.state_dict()), DIR/f"h57_{seed}.pt")
    return net


def train_expert(seed, x, y, path, weights=None):
    torch.manual_seed(seed)
    net = Expert()
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(.001))
    net.template.copy_(path[y.bool()].mean(0))
    timing = onset(path)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(40):
        for i in torch.randperm(len(x), generator=gen).split(128):
            pred, logits, z = net(x[i])
            start = y[i].bool()
            loss = F.binary_cross_entropy_with_logits(logits, y[i], weight=None if weights is None else weights[i])
            if start.any():
                loss = loss + F.smooth_l1_loss(pred[start], path[i][start])
                loss = loss + .2*F.cross_entropy(z[start], timing[i][start])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
    return net.eval()


def replace(plan, active, candidate):
    out = plan.copy()
    out[active, :, 0] = candidate[active]
    return out


class StartPolicy(Dynamic):
    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        old = super().plan(mode, pose, raw, actors)
        pred, logit, z = self.net(torch.tensor(features(raw), dtype=torch.float32))
        if len(self.active) == 1:
            self.aux = dict(prob=logit.sigmoid().numpy(), timing=z.argmax(1).numpy(),
                            conditional=pred.numpy())
        if self.variant == "mean":
            pred = self.net.template.expand_as(pred)
        elif self.variant == "weighted":
            pred = pred*logit.sigmoid()[:, None]
        new = replace(old, self.active[-1], pred.numpy())
        if len(self.active) == 1:
            self.first = new
        return new


def evaluate(path, seed, resume=False):
    assert seed in SEEDS
    gate, d = inputs()
    policy = StartPolicy(gate, seed, path, "lead")
    if resume:
        ck = torch.load(DIR/f"h57_{seed}.pt", weights_only=True, map_location="cpu")
        assert ck["seed"] == seed and ck["split"] == digest()
        policy.net = Expert().eval()
        policy.net.load_state_dict(ck["state"])
    else:
        policy.net = fit(seed, gate)
    rings = list(policy.layers[1].values()) + policy.layers[2]
    with np.load(DIR/f"h56_base_{seed}.npz") as a:
        assert a["split"].item() == digest() and a["seed"].item() == seed
        np.testing.assert_array_equal(a["T"], d["T"])
        baseline = a["active"]
        original = a["plans"][:, 0]
        before = {k:a[k] for k in METRICS}
    for variant in MODES[1:]:
        dest = DIR/f"h57_{variant}_{seed}.npz"
        if resume and dest.exists():
            with np.load(dest) as z:
                assert (z["seed"].item(), z["split"].item(), z["mode"].item()) == (seed, digest(), variant)
                np.testing.assert_array_equal(z["T"], d["T"])
                for key in METRICS:
                    assert z[key].shape == (len(d["T"]),) and np.isfinite(z[key]).all()
            continue
        policy.variant, policy.active = variant, []
        trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        active = np.stack(policy.active, 1)
        np.testing.assert_array_equal(np.argmax(np.c_[active, np.ones(len(active))], 1),
                                      np.argmax(np.c_[baseline, np.ones(len(active))], 1))
        np.testing.assert_array_equal(policy.first[:, :, 1], original[:, :, 1])
        values = stats(trace, d, rings)
        for k in METRICS:
            np.testing.assert_array_equal(values[k][~baseline.any(1)], before[k][~baseline.any(1)])
        np.savez(dest, split=digest(), T=d["T"], seed=seed,
                 mode=variant, first=policy.first, active=active, **policy.aux,
                 **{k:values[k] for k in METRICS})
        print(seed, variant, values["mean_error"].mean(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "prepare":
        prepare()
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]), resume="--resume" in sys.argv)
