"""Causal moving-lead score terms from the frozen ranker's signed-log state."""
import math
import torch
from torch import nn

MODES = ("motion", "timing")


def context(obs):
    # ranking.features: 13 core, 5 ego, 7 filtered lead fields.
    z = obs[:, 0, 13:25]
    x = z.sign() * z.abs().expm1()
    speed, acceleration = x[:, 0], x[:, 3]
    gap, rate = x[:, 6], x[:, 9]
    valid = ((z[:, 0] >= math.log1p(1.)) & (x[:, 5] > 0) &
             (x[:, 8] > 0) & (gap > 0))
    closing = (-rate).clamp_min(0)
    # Capped inverse times use reference-point distances, not bumper clearance.
    inv_ttc = closing / gap.clamp_min(.01)
    inv_thw = speed / gap.clamp_min(.01)
    # Current longitudinal speed minus fitted history slope is a trend.
    drop = torch.where(x[:, 10] > 0, (x[:, 11] - (speed + rate)).clamp_min(0), 0.)
    values = torch.stack([torch.ones_like(speed), speed/10, acceleration/2,
                          gap/20, -rate/5, inv_ttc*3, inv_thw*2, drop,
                          drop * inv_thw], 1).clamp(-3, 3)
    return valid, torch.where(valid[:, None], values, 0.)


def design(obs, pred, mode):
    if mode not in MODES:
        raise ValueError(mode)
    _, x = context(obs)
    if mode == "motion":
        x = x[:, :5]
    forward = pred[:, :, -1, 0]
    short = ((forward.mean(1, keepdim=True) - forward)/3).clamp(-3, 3)
    return short[:, :, None] * x[:, None, :]


class BrakeHead(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros({"motion":5, "timing":9}[mode]))

    def forward(self, logits, terms):
        return logits + (terms @ self.weight).clamp(-2, 2)

