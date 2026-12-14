"""Longitudinal start experts and speed-dependent routing. Preserve lateral plans."""
import torch
from torch import nn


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


def replace(plan, active, candidate):
    out = plan.copy()
    out[active, :, 0] = candidate[active]
    return out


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


def mix_weight(mode, x, router):
    speed = x[:, :1]
    if mode == "hard":
        return torch.zeros_like(speed)
    if mode == "weighted":
        return torch.ones_like(speed)
    if mode == "switch":
        return (speed >= .1).float()
    if mode == "smooth":
        t = ((speed-.05)/.1).clamp(0,1)
        return t*t*(3-2*t)
    if mode == "learned":
        return router(x)
    raise ValueError(mode)
