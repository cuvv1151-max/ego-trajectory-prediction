"""Train a longitudinal start expert; freeze gate, lateral plan and tracking."""
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS, METRICS, Dynamic, digest, inputs, TRAIN, load
from src.datasets.replay import logged_xy
from src.evaluation.replay import groups, stats
from src.features.observations import observations
from src.features.start import features, initial_features
from src.models.checkpoints import load_model
from src.models.start import Expert, onset, integrate, replace
from src.simulation.replay import run
from src.training.start import train_expert

MODES = ("base", "mean", "expert", "weighted")


def prepare():
    rows, labels, paths, drives = [], [], [], set()
    for part in TRAIN:
        d = load(part)
        assert drives.isdisjoint(d["parent"])
        drives.update(d["parent"])
        g = groups(d)
        low = ~g["moving"]
        rows.append(initial_features(d)[low])
        labels.append(g["start"][low])
        paths.append(logged_xy(d["times"][low], d["poses"][low], 4)[:, :, 0])
    x, y, path = np.vstack(rows), np.concatenate(labels), np.vstack(paths)
    assert (x[:, 0] < .5).all()
    np.savez(DIR/"h57_train.npz", split=digest(), drives=sorted(drives), x=x, y=y, path=path)
    print("low, starts, late starts", len(y), y.sum(), (onset(torch.tensor(path[y]))==6).sum().item())


def fit(seed, gate, *, output=DIR, **training):
    with np.load(DIR/"h57_train.npz") as a:
        assert a["split"].item() == digest()
        np.testing.assert_array_equal(a["drives"], gate["drives"])
        x, y, path = [torch.tensor(a[k], dtype=torch.float32) for k in ("x","y","path")]
    net = train_expert(seed, x, y, path, **training)
    torch.save(dict(seed=seed, split=digest(), state=net.state_dict()), output/f"h57_{seed}.pt")
    return net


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


def evaluate(path, seed, resume=False, *, checkpoint_dir=DIR, output=DIR, variants=MODES[1:]):
    assert seed in SEEDS
    gate, d = inputs()
    policy = StartPolicy(gate, seed, path, "lead")
    if resume:
        policy.net = load_model(Expert(), checkpoint_dir / f"h57_{seed}.pt", seed=seed, split=digest())
    else:
        policy.net = fit(seed, gate, output=output)
    rings = list(policy.layers[1].values()) + policy.layers[2]
    with np.load(DIR/f"h56_base_{seed}.npz") as a:
        assert a["split"].item() == digest() and a["seed"].item() == seed
        np.testing.assert_array_equal(a["T"], d["T"])
        baseline = a["active"]
        original = a["plans"][:, 0]
        before = {k:a[k] for k in METRICS}
    for variant in variants:
        dest = output/f"h57_{variant}_{seed}.npz"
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
