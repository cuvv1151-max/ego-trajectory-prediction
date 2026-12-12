"""Low-speed candidate interactions using only the current filtered lead history."""
import torch
from torch import nn
from torch.distributions import Categorical
from src.models.ppo import ActorCritic


def interactions(x, pred):
    dt = x[:, 11]
    ego = -x[:, 6:8] / dt[:, None]
    valid = (ego.norm(dim=1) < .5) & (x[:, 12] > 0) & (x[:, 15] > 0)
    gap_rate = x[:, 16]
    lead_v = gap_rate + ego[:, 0]
    trend = x[:, 19] > 0
    # Difference from the multi-frame slope, not physical acceleration.
    change = torch.where(trend, lead_v - x[:, 20], 0.)
    hist = torch.cat((x[:, :8].reshape(-1, 4, 2), x.new_zeros(len(x), 1, 2)), 1)
    slow = (hist.diff(dim=1).norm(dim=2) / x[:, 8:12] < .5).float()
    duration = (slow.flip(1).cumprod(1).flip(1) * x[:, 8:12]).sum(1)
    context = torch.stack([lead_v, gap_rate, change, duration, x[:, 13] / 10,
                           (lead_v > .5).float(), trend.float()], 1).clamp(-3, 3)
    forward = pred[:, :, -1, 0].clamp(0, 6) / 2
    return torch.where(valid[:, None, None], forward[:, :, None] * context[:, None, :], 0.)


class LeadActorCritic(ActorCritic):
    def __init__(self, width):
        super().__init__(width - 7)
        self.adjust = nn.Parameter(torch.zeros(7))

    def forward(self, obs, prior):
        base, extra = obs.split([obs.size(-1) - 7, 7], dim=-1)
        logits = prior + self.actor(base).squeeze(-1) + extra @ self.adjust
        return Categorical(logits=logits), self.critic(base.mean(1)).squeeze(-1)
