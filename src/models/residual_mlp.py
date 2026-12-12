"""Fit a 48-unit residual MLP with Adam using only training rows."""

import numpy as np
from src.settings import CFG


def train_residual(features, baseline, seed, train, Y, checkpoint=None):
    rng = np.random.default_rng(seed)
    mean, std = features[train].mean(0), features[train].std(0)
    x = (features - mean) / np.maximum(std, 0.01)
    target = (Y - baseline).reshape(-1, 12)
    scale = np.maximum(target[train].std(0), 0.1)
    y = target / scale
    w = rng.normal(size=(x.shape[1], 48)) / np.sqrt(x.shape[1])
    b = np.zeros(48)
    u = rng.normal(size=(48, 12)) * 0.01
    c = np.zeros(12)
    params = [w, b, u, c]
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    indices = np.flatnonzero(train)
    step = 0
    for _ in range(CFG["epochs"]):
        for batch in np.array_split(
            rng.permutation(indices), int(np.ceil(len(indices) / CFG["batch_size"]))
        ):
            h = np.tanh(x[batch] @ w + b)
            d = 2 * (h @ u + c - y[batch]) / (len(batch) * 12)
            dh = (d @ u.T) * (1 - h * h)
            step += 1
            for j, grad in enumerate([x[batch].T @ dh, dh.sum(0), h.T @ d, d.sum(0)]):
                first[j] = 0.9 * first[j] + 0.1 * grad
                second[j] = 0.999 * second[j] + 0.001 * grad**2
                params[j] -= (
                    0.001
                    * (first[j] / (1 - 0.9**step))
                    / (np.sqrt(second[j] / (1 - 0.999**step)) + 1e-8)
                )

    if checkpoint is not None:
        np.savez(checkpoint, mean=mean, std=std, w=w, b=b, u=u, c=c, scale=scale)
    return baseline + ((np.tanh(x @ w + b) @ u + c) * scale).reshape(-1, 6, 2)
