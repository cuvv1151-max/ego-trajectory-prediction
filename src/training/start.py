"""Deterministic minibatch schedule shared by expert fitting and drive folds."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.start import Expert, onset


def train_expert(seed, x, y, path, weights=None, *, epochs=40, batch_size=128, lr=.003):
    torch.manual_seed(seed)
    net = Expert()
    net.mu.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(.001))
    net.template.copy_(path[y.bool()].mean(0))
    timing = onset(path)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for i in torch.randperm(len(x), generator=gen).split(batch_size):
            pred, logits, z = net(x[i])
            start = y[i].bool()
            loss = F.binary_cross_entropy_with_logits(logits, y[i], weight=None if weights is None else weights[i])
            if start.any():
                loss = loss + F.smooth_l1_loss(pred[start], path[i][start])
                loss = loss + .2*F.cross_entropy(z[start], timing[i][start])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
    return net.eval()
