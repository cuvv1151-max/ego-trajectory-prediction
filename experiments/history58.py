"""Fixed gate and frozen original expert, with rejection back to the linear plan."""
import sys
from pathlib import Path
import torch
import numpy as np
from experiments.history57 import (Expert, DIR, SEEDS, METRICS, digest, inputs, features,
                                   Dynamic, replace, run, stats, observations)
from experiments.history58_fit import offset, sigmoid

MODES = ("weighted", "cal", "fixed", "dynamic", "confirm", "hard")


def accept(mode, active, previous, x, z, cuts):
    if mode == "fixed":
        return active & (z > cuts[0])
    if mode == "dynamic":
        return active & (z-offset(x) > cuts[1])
    if mode == "confirm":
        return active & previous
    if mode not in ("cal", "hard"):
        raise ValueError(mode)
    return active


def subset(d, use):
    ids = np.flatnonzero(use)
    starts = d["offsets"][65*ids]
    ends = d["offsets"][65*(ids+1)]
    parts = [d["boxes"][a:b] for a,b in zip(starts, ends)]
    counts = np.diff(d["offsets"]).reshape(-1,65)[ids].ravel()
    return dict(poses=d["poses"][ids], times=d["times"][ids],
                boxes=np.concatenate(parts), offsets=np.r_[0,counts.cumsum()])


class Calibrated(Dynamic):
    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        old = super().plan(mode, pose, raw, actors)
        x = features(raw)
        pred, score, _ = self.net(torch.tensor(x, dtype=torch.float32))
        z = score.numpy()
        if self.variant != "hard":
            z = self.beta[0]+self.beta[1]*z.astype(float)
        active = self.active[-1]
        previous = self.active[-2] if len(self.active)>1 else np.zeros_like(active)
        use = accept(self.variant, active, previous, x, z, self.cuts)
        self.used.append(use)
        new = replace(old, use, pred.numpy()*sigmoid(z)[:,None])
        if len(self.active)==1:
            self.first = new
        return new


def evaluate(path, seed, resume=False, verify=False):
    assert seed in SEEDS
    gate, full = inputs()
    policy = Calibrated(gate, seed, path, "lead")
    rings = list(policy.layers[1].values()) + policy.layers[2]
    with np.load(DIR/f"h58_cal_{seed}.npz") as cal:
        assert cal["split"].item()==digest() and cal["seed"]==seed
        policy.beta, policy.cuts = cal["beta"], cal["cuts"]
    with np.load(DIR/f"h57_weighted_{seed}.npz") as z:
        assert z["split"].item()==digest() and z["seed"]==seed and z["mode"]=="weighted"
        np.testing.assert_array_equal(z["T"], full["T"])
        ref = {k:z[k] for k in (*METRICS,"first","active","prob")}
    # Until the first activation all systems are identical. Never-active clips
    # can be copied exactly. No activation schedule is supplied to the policy.
    use = ref["active"].any(1)
    if verify:
        use = np.ones_like(use)
    d = subset(full, use)
    raw, _ = observations(full["poses"][:,:5],full["times"][:,:5],full["boxes"],full["offsets"],range(5))
    x = torch.tensor(features(raw),dtype=torch.float32)
    for mode in (("hard",) if verify else MODES[1:]):
        dest = DIR/f"h58_eval_{mode}_{seed}.npz"
        if resume and not verify and dest.exists():
            with np.load(dest) as a:
                assert a["mode"]==mode and a["seed"]==seed and a["split"]==digest()
                np.testing.assert_array_equal(a["T"],full["T"])
            continue
        key = "h58_hard" if mode=="hard" else "h57"
        ck = torch.load(DIR/f"{key}_{seed}.pt", weights_only=True, map_location="cpu")
        assert ck["seed"]==seed and ck["split"]==digest()
        policy.net = Expert().eval()
        policy.net.load_state_dict(ck["state"])
        with torch.no_grad():
            logits = policy.net(x)[1].numpy().astype(float)
        if mode!="hard":
            np.testing.assert_allclose(sigmoid(logits), ref["prob"], atol=1e-6)
            logits = policy.beta[0]+policy.beta[1]*logits
        policy.active, policy.used, policy.variant = [], [], mode
        trace = run(policy, "greedy", d["poses"][:,:5], d["times"][:,:5], d["boxes"],d["offsets"])
        values = stats(trace,d,rings)
        active = np.stack(policy.active,1)
        assert active.shape == (use.sum(), 12)
        np.testing.assert_array_equal(active.any(1), ref["active"][use].any(1))
        np.testing.assert_array_equal(active.argmax(1),ref["active"][use].argmax(1))
        out = {k:ref[k].copy() for k in (*METRICS,"first")}
        for k in METRICS:
            out[k][use] = values[k]
        out["first"][use] = policy.first
        np.testing.assert_allclose(out["first"][:,:,1],ref["first"][:,:,1],atol=1e-5)
        used = np.zeros_like(ref["active"])
        used[use] = np.stack(policy.used,1)
        if verify:
            with np.load(dest) as a:
                np.testing.assert_array_equal(a["used"], used)
                for k in (*METRICS, "first"):
                    np.testing.assert_allclose(a[k],out[k],atol=1e-5,rtol=1e-6)
            print("Verified full replay",seed,mode,flush=True)
            continue
        np.savez(dest, seed=seed, mode=mode, split=digest(), T=full["T"], used=used,
                 prob=sigmoid(logits), **out)
        print(seed, mode, use.sum(), out["mean_error"].mean(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    evaluate(Path(sys.argv[1]), int(sys.argv[2]), "--resume" in sys.argv, "--verify" in sys.argv)
