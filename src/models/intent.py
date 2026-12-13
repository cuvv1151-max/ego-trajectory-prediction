"""Four-way motion classification and optional low-speed plan reweighting."""
import torch
from torch import nn
from src.models.lead_policy import LeadActorCritic

CLASSES = ("hold", "start", "creep", "moving")


def intent_class(speed, excursion):
    slow = torch.where(excursion <= .5, 0, torch.where(excursion >= 2., 1, 2))
    return torch.where(speed >= .5, 3, slow).long()


def reweight(scores, logits, pred, speed):
    # A class prior is applied only when the current ego is slow.
    peak = pred.norm(dim=-1).amax(dim=2)
    types = intent_class(speed[:, None], peak)
    bonus = logits.log_softmax(1).gather(1, types)
    return scores + torch.where(speed[:, None] < .5, .5 * bonus, 0.)


class IntentNet(LeadActorCritic):
    def __init__(self, width):
        super().__init__(width)
        self.intent = nn.Sequential(nn.Linear(33, 32), nn.SiLU(), nn.Linear(32, 4))

    def forward(self, obs, prior, speed):
        base, extra = obs.split([obs.size(-1) - 7, 7], dim=-1)
        hidden = self.actor[:-1](base)
        scores = prior + self.actor[-1](hidden).squeeze(-1) + extra @ self.adjust
        pooled = torch.cat([hidden.mean(1), speed[:, None].clamp_max(2.)], 1)
        return scores, self.intent(pooled)
