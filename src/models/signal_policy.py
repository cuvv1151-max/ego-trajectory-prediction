"""Small residual scorer, restricted to observed low-speed approaches."""
import torch
from torch import nn


def signal_terms(pred, speed, features, mode):
    if mode not in ("distance", "light"):
        raise ValueError(mode)
    approach, gap, red, green, changed = features[:, :5].unbind(1)
    # Same eligibility in both arms isolates the information in color and transition.
    valid = (approach > 0) & (speed < .5) & ((red + green) == 1)
    proximity = (1 - gap / 40).clamp(0, 1)
    context = torch.stack([approach, proximity, red - green, (red - green) * proximity,
                           changed * green, changed * red], 1)
    if mode == "distance":
        context = context[:, :2]
    extent = pred.norm(dim=-1).amax(2).clamp_max(4) / 2
    return valid, extent[:, :, None] * context[:, None, :]


class SignalHead(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(2 if mode == "distance" else 6))

    def forward(self, logits, pred, speed, features):
        valid, terms = signal_terms(pred, speed, features, self.mode)
        return torch.where(valid[:, None], logits + (terms @ self.weight).clamp(-3, 3), logits)
