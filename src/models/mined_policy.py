"""Low-speed logit correction from current and historical features only."""
import math
import torch
from torch import nn


def design(obs, pred, lights):
    # Signed-log core features follow src.models.ranking.features.
    a = obs[:, 0]
    v = a[:, 17].expm1()
    lead, valid = a[:, 18] > 0, a[:, 21] > 0
    gap = a[:, 19].expm1().clamp(0, 40) / 40
    relative = a[:, 22].sign() * a[:, 22].abs().expm1()
    red, green, change = lights[:, 2:5].unbind(1)
    near = (1 - lights[:, 1]/40).clamp(0, 1)
    context = torch.stack([torch.ones_like(v), (v*5).clamp(0, 2), a[:, 16].clamp(-1, 1),
                           lead.float(), valid.float(), gap * lead, relative.clamp(-2, 2) * valid,
                           red, green, red*near, green*near, green*change, red*change], 1)
    extent = pred.norm(dim=-1).amax(2).clamp_max(4.) / 2
    terms = extent[:, :, None] * context[:, None, :]
    return torch.where((a[:, 17] < math.log1p(.5))[:, None, None], terms, 0.)


class LowSpeedHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(13))

    def forward(self, scores, terms):
        return scores + (terms @ self.weight).clamp(-3, 3)
