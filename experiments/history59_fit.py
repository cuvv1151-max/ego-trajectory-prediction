"""Nested drive folds for two-expert stacking on Boston train only."""
import sys
from itertools import combinations
import numpy as np
import torch
from torch import nn
from experiments.history57 import DIR, SEEDS, digest, train_expert


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, 8), nn.SiLU(), nn.Linear(8, 1), nn.Sigmoid())
        self.register_buffer("mu", torch.zeros(14))
        self.register_buffer("sd", torch.ones(14))

    def forward(self, x):
        return self.net(((x-self.mu)/self.sd).clamp(-5,5))


@torch.no_grad()
def forecast(net, x):
    path, score, _ = net(x)
    return path * score.sigmoid()[:,None]


def train_router(seed):
    assert seed in SEEDS
    with np.load(DIR/"h57_train.npz") as a, np.load(DIR/"h58_fold.npz") as b:
        assert a["split"].item() == b["split"].item() == digest()
        x, y, path = [torch.tensor(a[k],dtype=torch.float32) for k in ("x","y","path")]
        fold, hold = b["fold"], b["hold"]
    assert set(fold)==set(range(4)) and len(fold)==len(x)
    # For each outer fold, score each remaining fold without seeing either.
    inner = np.full((4,len(x)), np.nan)
    for i,j in combinations(range(4),2):
        use = (fold != i) & (fold != j)
        net = train_expert(seed,x[use],y[use],path[use])
        with torch.no_grad():
            for outer, val in ((i,j),(j,i)):
                inner[outer,fold==val] = net(x[fold==val])[1].numpy()
    weighted, hard = torch.empty_like(path), torch.empty_like(path)
    for i in range(4):
        train = fold != i
        score = inner[i,train]
        assert np.isfinite(score).all()
        difficult = hold[train] & (score >= np.quantile(score[hold[train]], .9))
        w = torch.tensor(1+2*difficult, dtype=torch.float32)
        for out, weights in ((weighted,None),(hard,w)):
            net = train_expert(seed,x[train],y[train],path[train],weights)
            out[~train] = forecast(net,x[~train])
    torch.manual_seed(seed)
    gate = Router()
    gate.mu.copy_(x.mean(0))
    gate.sd.copy_(x.std(0).clamp_min(.001))
    opt = torch.optim.AdamW(gate.parameters(),lr=.01)
    for _ in range(200):
        pred = torch.lerp(hard, weighted, gate(x))
        loss = (pred-path).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    torch.save(dict(seed=seed,split=digest(),state=gate.state_dict()),DIR/f"h59_router_{seed}.pt")
    print(seed, "router fitted", len(x), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    train_router(int(sys.argv[1]))
