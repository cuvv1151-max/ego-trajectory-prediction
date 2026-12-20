"""Geometry for vehicle queries and lane-segment keys, after batch mirroring."""
from typing import NamedTuple

import torch


class Relations(NamedTuple):
    features: torch.Tensor  # B,K,M,4
    valid: torch.Tensor     # B,K,M (True for allowed pairs)
    matched: torch.Tensor   # B,K (False also for padding)


def relations(batch, chunk=8):
    """Return longitudinal, left, cos and sin of vehicle relative to lane tangent.

    Select the closest eligible point per segment, breaking ties by point order.
    A missing relation has zero features. Only matched queries may enter attention.
    """
    agents, lanes = batch["agents"], batch["lanes"]
    active, used = batch["agent_mask"], batch["lane_mask"]
    if (chunk < 1 or agents.ndim != 4 or agents.shape[-1] != 7 or agents.shape[2] == 0
            or lanes.ndim != 4 or lanes.shape[-1] != 4 or lanes.shape[2] == 0
            or agents.shape[0] != lanes.shape[0] or active.shape != agents.shape[:2]
            or used.shape != lanes.shape[:2] or active.dtype != torch.bool or used.dtype != torch.bool):
        raise ValueError("Invalid relation inputs")
    now = agents[:, :, -1].float()
    active = active & (now[..., 6] > .5)
    shape = (*active.shape, used.size(1))
    features = now.new_zeros((*shape, 4))
    valid = active.new_zeros(shape)
    x, y, c, s = lanes.float()[:, None].unbind(-1)
    for start in range(0, now.size(1), chunk):
        slot = slice(start, start+chunk)
        px, py, pc, ps = now[:,slot,None,None,:4].unbind(-1)
        dx, dy = px-x, py-y
        d2 = dx.square()+dy.square()
        dot = c*pc+s*ps
        eligible = (active[:,slot,None,None] & used[:,None,:,None]
                    & (d2 <= 16.) & (dot >= .5))
        distance, idx = d2.masked_fill(~eligible, torch.inf).min(-1)
        ok = distance.isfinite()

        def take(t):
            return t.expand_as(d2).gather(-1,idx.unsqueeze(-1)).squeeze(-1)

        u, v, co, si = map(take, (dx, dy, c, s))
        values = torch.stack((co*u+si*v, co*v-si*u, take(dot),
                              co*ps.squeeze(-1)-si*pc.squeeze(-1)), -1)
        features[:,slot] = values.masked_fill(~ok[...,None], 0.)
        valid[:,slot] = ok
    return Relations(features,valid,valid.any(-1))
