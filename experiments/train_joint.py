"""Matched training budgets for mixed batches and sequential adaptation."""
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from experiments.train_topk import make_model
from experiments.evaluate_temporal import SEEDS

ROOT = Path("artifacts")
OUT = ROOT / "joint"
METHODS = ("source", "mixed", "sequential")


def verified():
    manifest = (OUT / "split.json").read_text()
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    if (OUT / "verified.sha256").read_text() != digest:
        raise ValueError("Run prepare_joint and verify split first")
    return digest


def stream(n, length, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.cat([torch.randperm(n, generator=gen)
                      for _ in range(math.ceil(length / n))])[:length]


def schedule(n, m, seed, method):
    """Match the source baseline's 30 passes, including the partial batches."""
    assert method in ("mixed", "sequential") and n % 2 == 0
    src = stream(n, 15*n, seed)
    tgt = n + stream(m, 15*n, seed + 1000)
    if method == "mixed":
        indices = torch.stack([src, tgt], dim=1).flatten()
    else:
        indices = torch.cat([src, tgt])
    for epoch in indices.reshape(30, n):
        yield from epoch.split(256)


def checkpoint(method, seed):
    path = (ROOT / "temporal" / f"time_full_{seed}.pt" if method=="source"
            else OUT / f"{method}_{seed}.pt")
    p = torch.load(path, weights_only=True, map_location="cpu")
    assert (p["mode"], p["seed"], p["epochs"]) == ("time_full",seed,30)
    if method != "source":
        assert p["digest"] == verified() and p["method"] == method
    return p


def train():
    digest = verified()
    torch.set_num_threads(3)
    keys = ("X","A","Y","B")
    with np.load(ROOT / "topk.npz") as z:
        train_idx = ~z["val"]
        src = [torch.from_numpy(z[k][train_idx]).float() for k in keys]
    with np.load(OUT / "train.npz") as z:
        tgt = [torch.from_numpy(z[k]).float() for k in keys]
    n, m = len(src[0]), len(tgt[0])
    assert n == 20468 and m > 0
    x, a, y, b = [torch.cat([u,v]) for u,v in zip(src,tgt)]
    del src,tgt
    print("Train windows", n,m, "unique target windows per seed",min(m,15*n),flush=True)
    for seed in SEEDS:
        old = checkpoint("source",seed)
        mu, sd, scale = [old[k] for k in ("mu","sd","scale")]
        torch.testing.assert_close(mu,x[:n].mean(0))
        torch.testing.assert_close(sd,x[:n].std(0,unbiased=False).clamp_min(.01))
        torch.testing.assert_close(scale,(y[:n]-b[:n]).std(0,unbiased=False).clamp_min(.1))
        u = (x - mu) / sd
        target = ((y-b)/scale).flatten(1)
        for method in METHODS[1:]:
            torch.manual_seed(seed)
            model = make_model("time_full")
            opt = torch.optim.Adam(model.parameters(),lr=.001)
            for step, idx in enumerate(schedule(n,m,seed,method),1):
                opt.zero_grad(set_to_none=True)
                loss = (model(u[idx], a[idx])-target[idx]).square().mean()
                loss.backward()
                opt.step()
            assert step == 2400 and torch.isfinite(loss)
            torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, scale=scale,
                            seed=seed, epochs=30, mode="time_full", method=method,
                            digest=digest, steps=step),OUT / f"{method}_{seed}.pt")
            print(seed,method,step,flush=True)


if __name__ == "__main__":
    train()
