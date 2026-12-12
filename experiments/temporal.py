"""Temporal encoder for four observed intervals and a candidate-aware query."""
import torch
from torch import nn


class Temporal(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.ego = nn.Linear(3, 24)
        self.car = nn.Sequential(nn.Linear(9, 24), nn.Tanh(), nn.Linear(24, 24))
        self.query = nn.Sequential(nn.Linear(21, 48), nn.Tanh())
        self.position = nn.Parameter(torch.randn(1, 4, 24) * 0.1)
        self.encoder = nn.TransformerEncoderLayer(
            24, 4, dim_feedforward=48, batch_first=True, dropout=0.0
        )
        self.head = nn.Sequential(nn.Linear(72, 48), nn.Tanh(), nn.Linear(48, 12))

    def encode(self, x, a):
        if self.mode == "time_masked":
            a = torch.zeros_like(a)
        valid = a[..., 4:5].bool() & a[:, :, -1:, 4:5].bool()
        pos = a[..., :4].masked_fill(~valid, 0)
        pair = valid[:, :, 1:] & valid[:, :, :-1]
        change = (pos[:, :, 1:] - pos[:, :, :-1]).masked_fill(~pair, 0)
        # Positions are in units of 40 m. Scale differences to units of 5 m.
        h = self.car(torch.cat([pos[:, :, 1:], change * 8, pair.float()], -1))
        mask = valid[:, :, 1:]
        context = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        motion = torch.cat([x[:, :8].reshape(-1, 4, 2), x[:, 8:12, None]], -1)
        steps = self.ego(motion) + context + self.position
        q = self.query(x)
        tokens = torch.cat([steps, q[:, None, :24]], 1)
        return q, self.encoder(tokens)

    def forward(self, x, a):
        q, memory = self.encode(x, a)
        return self.head(torch.cat([q, memory[:, -1]], 1))
