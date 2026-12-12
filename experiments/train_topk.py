"""PyTorch ablation using the same nuScenes windows, splits and six forecast horizons."""

import argparse, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader


class Forecast(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "single":
            self.base = nn.Sequential(nn.Linear(21, 48), nn.Tanh(), nn.Linear(48, 12))
            return
        self.ego = nn.Sequential(nn.Linear(21, 48), nn.Tanh())
        self.agent = nn.Sequential(nn.Linear(25, 48), nn.Tanh())
        self.attn = (
            nn.MultiheadAttention(48, 4, batch_first=True)
            if mode == "attention5"
            else None
        )
        self.head = nn.Sequential(nn.Linear(96, 48), nn.Tanh(), nn.Linear(48, 12))

    def forward(self, x, a):
        if self.mode == "single":
            return self.base(x)
        q = self.ego(x)
        a = a[:, : 3 if self.mode == "mean3" else 5]
        valid = a[:, :, -1, 4].bool()
        h = self.agent(a.flatten(2))
        if self.attn is None:
            pooled = (h * valid.unsqueeze(-1)).sum(1) / valid.sum(
                1, keepdim=True
            ).clamp_min(1)
        else:
            # A finite sentinel for empty neighborhoods. Zero its output after attention.
            empty = ~valid.any(1)
            pad = ~valid
            pad[:, 0] = pad[:, 0] & ~empty
            pooled = self.attn(
                q[:, None], h, h, key_padding_mask=pad, need_weights=False
            )[0][:, 0]
            pooled = pooled.masked_fill(empty[:, None], 0.0)
        return self.head(torch.cat([q, pooled], 1))


def make_model(mode):
    if mode in ("time_masked", "time_full"):
        from experiments.temporal import Temporal
        return Temporal(mode)
    return Forecast(mode)


def run(
    cache,
    output,
    epochs=30,
    seeds=(17, 37, 73),
    device="cuda",
    batch=256,
    control=False,
    temporal=False,
):
    torch.set_num_threads(3)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    print(
        torch.__version__,
        device,
        torch.cuda.get_device_name(0) if device == "cuda" else "",
        flush=True,
    )
    with np.load(cache) as z:
        x, a, y, b, val, dec, scene = [
            torch.from_numpy(z[k]).to(device)
            for k in ("X", "A", "Y", "B", "val", "dec", "scene")
        ]
    tr = ~val
    modes = ["single", "mean3", "mean5", "attention5"]
    if temporal:
        if control:
            raise ValueError("Temporal runs already include their masked control")
        modes = ["time_masked", "time_full"]
    if control:
        # Preserve inputs and optimizer settings except for masking all neighbor slots.
        a = torch.zeros_like(a)
        modes = ["mean5", "attention5"]
    assert tr.sum() == 20468 and val.sum() == 5088
    assert not set(scene[tr].tolist()) & set(scene[val].tolist())
    speed = x[:, 6:8].norm(dim=1) / x[:, 11]
    low = speed < 0.5
    exc = y.norm(dim=2).amax(1)
    masks = dict(
        all=val,
        hold=low & (exc <= 0.5),
        start=low & (exc >= 2),
        creep=low & (exc > 0.5) & (exc < 2),
        decel=dec,
    )
    mu = x[tr].mean(0)
    sd = x[tr].std(0, unbiased=False).clamp_min(0.01)
    x = (x - mu) / sd
    s = (y - b)[tr].std(0, unbiased=False).clamp_min(0.1)
    target = ((y - b) / s).flatten(1)
    indices = torch.where(tr)[0].cpu()
    data = TensorDataset(indices)
    rows = []

    def record(mode, seed, pred):
        err = (pred - y[val]).norm(dim=2)
        assert torch.isfinite(err).all()
        for name, mask in masks.items():
            e = err[mask[val]]
            if len(e):
                rows.append(
                    [mode, seed, name, len(e), e.mean().item(), e[:, -1].mean().item()]
                )
        print(
            mode,
            seed,
            "ADE/FDE",
            round(err.mean().item(), 5),
            round(err[:, -1].mean().item(), 5),
            flush=True,
        )
        with (output / "scores.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("model seed slice windows ADE FDE".split())
            w.writerows(rows)

    record("CV", 0, b[val])
    for seed in seeds:
        for mode in modes:
            torch.manual_seed(seed)
            model = make_model(mode).to(device)
            optim = torch.optim.Adam(model.parameters(), lr=0.001)
            loader = DataLoader(
                data,
                batch_size=batch,
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
            )
            for epoch in range(epochs):
                model.train()
                for (idx,) in loader:
                    i = idx.to(device)
                    optim.zero_grad(set_to_none=True)
                    loss = (model(x[i], a[i]) - target[i]).square().mean()
                    loss.backward()
                    optim.step()
                if (epoch + 1) % 10 == 0:
                    print(
                        mode,
                        seed,
                        epoch + 1,
                        "last batch MSE",
                        round(loss.item(), 5),
                        flush=True,
                    )
            model.eval()
            with torch.no_grad():
                pred = b[val] + model(x[val], a[val]).reshape(-1, 6, 2) * s
                record(mode, seed, pred)
            torch.save(
                dict(
                    state=model.state_dict(),
                    mu=mu,
                    sd=sd,
                    scale=s,
                    mode=mode,
                    seed=seed,
                    epochs=epochs,
                ),
                output / f"{mode}_{seed}.pt",
            )
    for mode in ["CV", *modes]:
        print(
            mode,
            "average ADE/FDE",
            np.mean([r[-2:] for r in rows if r[0] == mode and r[2] == "all"], axis=0),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="artifacts/topk.npz")
    p.add_argument("--out", default="artifacts/topk_run")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 37, 73])
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--control", action="store_true")
    p.add_argument("--temporal", action="store_true")
    args = p.parse_args()
    if args.temporal and args.out == "artifacts/topk_run":
        args.out = "artifacts/temporal"
    if args.control and args.out == "artifacts/topk_run":
        args.out = "artifacts/no_neighbors"
    run(
        args.cache,
        args.out,
        args.epochs,
        args.seeds,
        args.device,
        args.batch,
        args.control,
        args.temporal,
    )
