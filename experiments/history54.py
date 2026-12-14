"""Residual time envelope ablation using Boston train and dev only."""
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.history5 import (DIR, TRAIN, SEEDS, METRICS, Policy, digest, fetch,
                                  fit, lengths_of, load, read_map, run, stats)
from src.models.history5 import History5, ENVELOPES


def evaluate(seed, map_path, resume=False):
    if seed not in SEEDS:
        raise ValueError(seed)
    train = fetch(TRAIN)
    seq, prior, ctx, y, label = fetch(["dev"])
    d = load("dev")
    layers = read_map(map_path)
    lengths = lengths_of(layers[0])
    rings = list(layers[1].values()) + layers[2]
    for kind in ENVELOPES:
        dest = DIR/f"h54_{kind}_{seed}.npz"
        checkpoint = DIR/f"h54_{kind}_{seed}.pt"
        if resume and dest.exists():
            with np.load(dest) as old:
                assert (old["seed"].item(), old["kind"].item(), old["split"].item()) == (seed, kind, digest())
                np.testing.assert_array_equal(old["T"], d["T"])
                np.testing.assert_array_equal(old["label"], label.numpy())
                for k in ("ade", "first_step", "first_error", *METRICS):
                    assert old[k].shape == (len(y),) and np.isfinite(old[k]).all()
            print(seed, kind, "verified cached evaluation", flush=True)
            continue
        if kind == "quadratic":
            ck = torch.load(DIR/f"h5_fusion_{seed}.pt", weights_only=True, map_location="cpu")
            assert (ck["seed"], ck["mode"], ck["split"]) == (seed, "fusion", digest())
            model = History5("transformer").eval()
            model.load_state_dict(ck["state"])
        elif resume and checkpoint.exists():
            ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
            assert (ck["seed"], ck["mode"], ck["split"], ck["scale_kind"]) == (seed, "fusion", digest(), kind)
            model = History5("transformer", kind).eval()
            model.load_state_dict(ck["state"])
            print(seed, kind, "loaded saved weights", flush=True)
        else:
            model = fit(train, "fusion", seed, kind, destination=checkpoint)
        with torch.no_grad():
            p, z = model(seq, prior, ctx)
            out = dict(seed=seed, kind=kind, split=digest(), T=d["T"], label=label.numpy(),
                       cls=z.argmax(1).numpy(), ade=(p-y).norm(dim=-1).mean(1).numpy(),
                       first_step=p[:, 0].norm(dim=-1).numpy(),
                       first_error=(p[:, 0]-y[:, 0]).norm(dim=-1).numpy())
        if kind == "quadratic":
            with np.load(DIR/f"h5_eval_{seed}.npz") as old:
                assert old["split"].item() == digest()
                for k in ("T", "label", "cls", "ade"):
                    np.testing.assert_array_equal(out[k], old[k if k in ("T","label") else "fusion/"+k])
                for k in METRICS:
                    out[k] = old["fusion/"+k]
        else:
            policy = Policy("fusion", model, layers, lengths)
            trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
            values = stats(trace, d, rings)
            for k in METRICS:
                out[k] = values[k]
        np.savez(dest, **out)
        print(seed, kind, out["ade"].mean(), out["mean_error"].mean(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    evaluate(int(sys.argv[2]), Path(sys.argv[1]), resume="--resume" in sys.argv)
