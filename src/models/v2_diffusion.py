"""Diffusion planner for v2 (docs/v2_plan.md and docs/v2_dev.md, phase P2).

The scene encoder of the regression planner (src/models/v2_planner.py) feeds a denoiser over the
six plan points. Each denoiser block lets the points attend to one another and to every scene
token, and is conditioned on the noise level and the ego token (adaptive layer norm, zero at
start). The denoiser predicts the clean plan in normalised units (per point and axis, from the
training targets).

Noise follows a cosine schedule over a continuous level t in [0, 1]. Sampling is deterministic
DDIM with ten steps, so a plan depends only on the scene and the starting noise. start_noise
derives that noise from a key such as (model seed, clip, tick); the same key gives the same plan.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.models.v2_planner import SceneEncoder, batch, mlp, token_count

STEPS = 10


def alpha_bar(t, s=.008):
    """Share of signal left at noise level t (cosine schedule)."""
    f = torch.cos((t + s)/(1 + s)*math.pi/2)**2
    return (f/math.cos(s/(1 + s)*math.pi/2)**2).clamp(1e-5, 1.)


def embed(t, width):
    half = width//2
    freq = torch.exp(-math.log(10000.)*torch.arange(half, device=t.device)/half)
    angle = 1000*t[:, None]*freq
    return torch.cat([angle.sin(), angle.cos()], 1)


class CrossAttention(nn.Module):
    """Plan points attend to the scene tokens. Keys and values are computed once per scene
    (memory) and shared by every sample and denoising step; the queries of all samples of one
    scene go through together."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2*width)
        self.out = nn.Linear(width, width)

    def memory(self, tokens):
        n, m, w = tokens.shape
        k, v = self.kv(tokens).reshape(n, m, 2, self.heads, w//self.heads).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, memory, keep):
        n, length, w = x.shape
        q = self.query(x).reshape(n, length, self.heads, w//self.heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, *memory, attn_mask=keep,
                                           dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(1, 2).reshape(n, length, w))


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.cross = CrossAttention(width, heads, dropout)
        self.norm3 = nn.LayerNorm(width, elementwise_affine=False)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2*width, width))
        self.modulation = nn.Linear(width, 6*width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, c, memory, keep, samples):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(c)[:, None].chunk(6, -1)
        h = self.norm1(x)*(1 + scale1) + shift1
        x = x + gate1*self.attn(h, h, h, need_weights=False)[0]
        scenes = len(x)//samples
        x = x + self.cross(self.norm2(x).reshape(scenes, -1, x.shape[-1]), memory, keep).reshape(x.shape)
        h = self.norm3(x)*(1 + scale2) + shift2
        return x + gate2*self.ff(h)


class DiffusionPlanner(nn.Module):
    def __init__(self, width=128, layers=3, heads=4, dropout=.1, denoiser_layers=2):
        super().__init__()
        self.width = width
        self.encoder = SceneEncoder(width, layers, heads, dropout)
        self.register_buffer("mean", torch.zeros(6, 2))
        self.register_buffer("std", torch.ones(6, 2))
        self.point = mlp(2, width, width)
        self.position = nn.Parameter(torch.randn(6, width)*.02)
        self.level = mlp(width, width, width)
        self.context = nn.Linear(width, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(denoiser_layers))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final = nn.Linear(width, 2*width)
        self.out = nn.Linear(width, 2)
        for layer in (self.final, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def set_scale(self, targets):
        """Normalise plans by the per point and axis mean and spread of training targets (n, 6, 2)."""
        targets = torch.as_tensor(np.asarray(targets, np.float64))
        self.mean.copy_(targets.mean(0).float())
        self.std.copy_(targets.std(0).clamp_min(.05).float())

    def scene(self, b):
        tokens = self.encoder(b)
        n = len(tokens)
        keep = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=tokens.device), b["agent_mask"],
                          b["lane_mask"]], 1)[:, None, None]
        return tokens[:, 0], [block.cross.memory(tokens) for block in self.blocks], keep

    def denoise(self, x, level, scene, samples=1):
        """Clean plans (normalised) predicted from noisy plans x (scenes*samples, 6, 2), scene-major."""
        ego, memories, keep = scene
        c = self.level(embed(level, self.width)) + self.context(ego).repeat_interleave(samples, 0)
        h = self.point(x) + self.position
        for block, memory in zip(self.blocks, memories):
            h = block(h, c, memory, keep, samples)
        shift, scale = self.final(c)[:, None].chunk(2, -1)
        return self.out(self.norm(h)*(1 + scale) + shift)

    def loss(self, b, target, level=None, noise=None):
        """Per-sample mean squared error of the predicted clean plan, in normalised units."""
        x0 = (target - self.mean)/self.std
        level = torch.rand(len(x0), device=x0.device) if level is None else level
        noise = torch.randn_like(x0) if noise is None else noise
        a = alpha_bar(level)[:, None, None]
        pred = self.denoise(a.sqrt()*x0 + (1 - a).sqrt()*noise, level, self.scene(b))
        return ((pred - x0)**2).mean((1, 2))

    @torch.no_grad()
    def sample(self, b, noise, steps=STEPS):
        """Plans in metres (n, samples, 6, 2) from starting noise (n, samples, 6, 2), by DDIM."""
        n, k = noise.shape[:2]
        scene = self.scene(b)
        x = noise.reshape(n*k, 6, 2)
        grid = torch.linspace(1, 0, steps + 1, device=x.device)
        for t, after in zip(grid[:-1], grid[1:]):
            x0 = self.denoise(x, t.expand(n*k), scene, k)
            if float(after) == 0:
                x = x0
                break
            a, a_after = alpha_bar(t), alpha_bar(after)
            eps = (x - a.sqrt()*x0)/(1 - a).sqrt()
            x = a_after.sqrt()*x0 + (1 - a_after).sqrt()*eps
        return (x*self.std + self.mean).reshape(n, k, 6, 2)


def start_noise(keys, samples):
    """(len(keys), samples, 6, 2) starting noise; each key, a tuple of integers, fixes its own."""
    return np.stack([np.random.default_rng([int(v) for v in key]).standard_normal((samples, 6, 2))
                     for key in keys]).astype(np.float32)


def medoid(plans):
    """Per scene, the sample with the smallest summed distance to the other samples (n, k, 6, 2) -> (n, 6, 2).

    Distance between two plans is their mean point distance. Ties go to the earlier sample."""
    gaps = torch.linalg.norm(plans[:, :, None] - plans[:, None], dim=-1).mean(-1)
    return plans[torch.arange(len(plans), device=plans.device), gaps.sum(2).argmin(1)]


def medoid_within(plans, members):
    """Per scene, the medoid of the samples marked in members (n, k), which must not be empty."""
    gaps = torch.linalg.norm(plans[:, :, None] - plans[:, None], dim=-1).mean(-1)
    sums = (gaps*members[:, None, :]).sum(2).masked_fill(~members, float("inf"))
    return plans[torch.arange(len(plans), device=plans.device), sums.argmin(1)]


def gated(plans, speed, threshold, slow=2/3, reach=2., chunk=4096):
    """One plan per scene with a go threshold (docs/v2_dev.md, P2c); plans (n, k, 6, 2), speed (n,).

    A sample goes if its last point is at least reach metres away. Below speed slow, the scene goes
    only if at least a share threshold of its samples go, and plans with the medoid of the going
    samples, or else of the others. At slow or faster it plans with the medoid of all samples."""
    out = []
    for i in range(0, len(plans), chunk):
        many = torch.from_numpy(plans[i:i + chunk])
        go = torch.linalg.norm(many[:, :, -1], dim=-1) >= reach
        decide = torch.from_numpy(np.asarray(speed[i:i + chunk]) < slow)
        going = go.float().mean(1) >= threshold
        members = torch.where(going[:, None], go, ~go)
        members = torch.where(decide[:, None], members, torch.ones_like(go))
        out.append(medoid_within(many, members).numpy())
    return np.concatenate(out)


def hybrid(start, plans, speed, mode, slow=2/3, reach=2.):
    """One plan per scene from v1's plan start (n, 6, 2) and diffusion samples plans (n, k, 6, 2)
    (docs/v2_dev.md, P2d).

    At speed slow or faster: the medoid of all samples. Below it, mode "switch" takes v1's plan,
    and mode "gate" the medoid of the samples that agree with v1's plan on going (an end point
    reach metres away or more), or v1's plan if none agrees."""
    assert mode in ("gate", "switch")
    many = torch.from_numpy(np.asarray(plans, np.float32))
    start = np.asarray(start, np.float32)
    low = np.asarray(speed) < slow
    go = torch.linalg.norm(many[:, :, -1], dim=-1) >= reach
    v1_go = torch.from_numpy(np.linalg.norm(start[:, -1], axis=-1) >= reach)
    agree = torch.where(v1_go[:, None], go, ~go)
    use_v1 = low & ((mode == "switch") | ~agree.any(1).numpy())
    members = torch.where(torch.from_numpy(low & ~use_v1)[:, None], agree, torch.ones_like(go))
    out = medoid_within(many, members).numpy()
    out[use_v1] = start[use_v1]
    return out


def sample_rows(model, samples, table, route, keys, count, size=512):
    """Every sample's plans (n, count, 6, 2) in metres; keys holds one tuple per sample row."""
    model.eval()
    device = next(model.parameters()).device
    order = np.argsort(token_count(samples), kind="stable")
    out = np.zeros((len(order), count, 6, 2), np.float32)
    for start in range(0, len(order), size):
        rows = order[start:start + size]
        b = {k: v.to(device) for k, v in batch(samples, rows, table, route).items()}
        noise = torch.from_numpy(start_noise([keys[r] for r in rows], count)).to(device)
        out[rows] = model.sample(b, noise).cpu().numpy()
    return out


def choose(plans, chunk=4096):
    """One plan per scene: the only sample, or the medoid of several."""
    if plans.shape[1] == 1:
        return plans[:, 0]
    return np.concatenate([medoid(torch.from_numpy(plans[i:i + chunk])).numpy()
                           for i in range(0, len(plans), chunk)])
