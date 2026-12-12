"""Four learned queries predict corrections to a frozen single trajectory."""
import torch
from torch import nn
from torch.nn import functional as F


class Modes(nn.Module):
    def __init__(self, k=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, k, 24) * .35)
        self.context = nn.Linear(48, 24)
        self.decoder = nn.TransformerDecoderLayer(
            24, 4, dim_feedforward=48, dropout=0., batch_first=True
        )
        self.output = nn.Linear(24, 13)
        with torch.no_grad():
            self.output.weight.mul_(.1)
            self.output.bias.zero_()

    def forward(self, q, memory, baseline, scale):
        query = self.context(q)[:, None] + self.queries
        out = self.output(self.decoder(query, memory))
        correction = out[..., :12].reshape(len(q), -1, 6, 2) * scale
        return baseline[:, None] + correction, out[..., 12]


def distances(pred, truth):
    err = (pred - truth[:, None]).norm(dim=-1)
    return err.mean(-1), err[..., -1]


def wta(pred, logits, truth):
    ade, _ = distances(pred, truth)
    best, winner = ade.min(1)
    return best.mean() + .2 * F.cross_entropy(logits, winner)


def metrics(pred, logits, truth):
    ade, fde = distances(pred, truth)
    rows = torch.arange(len(pred), device=pred.device)
    top = logits.argmax(1)
    first = fde[rows, top]
    return dict(ADE=ade[rows, top], FDE=first, miss=(first > 2).float(),
                minADE=ade.amin(1), minFDE=fde.amin(1),
                minMiss=(fde.amin(1) > 2).float(),
                confidence=logits.softmax(1).amax(1),
                correct=(top == ade.argmin(1)).float())
