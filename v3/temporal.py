"""Development-only temporal agent ablation. No changes to the registered v2 planner."""
import torch
from torch import nn

from src.models.v2_diffusion import DiffusionPlanner
from src.models.v2_planner import SceneEncoder, mlp


class History(nn.Module):
    """Shared per-frame features, pooled by mean or self-attention at the current frame."""
    def __init__(self, mode, width, heads, dropout):
        super().__init__()
        if mode not in ("mean", "attention"):
            raise ValueError(mode)
        self.embed = mlp(7, width, width)
        self.block = None if mode == "mean" else nn.TransformerEncoderLayer(
            width, heads, 2*width, dropout, batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, agents, mask, times):
        n, k, h, _ = agents.shape
        valid = mask[..., None] & (agents[..., 6] > .5)
        # Only present vehicles have a valid current query. Never attend an empty row.
        active = valid[..., -1]
        if not active.any():
            return agents.new_zeros(n, k, self.norm.normalized_shape[0])
        x = agents[active][..., :6]
        keep = valid[active]
        time = times[:, None, :].expand(n, k, h)[active]
        x = torch.cat([x[..., :2]/10, x[..., 2:], time.unsqueeze(-1)], dim=-1)
        features = self.embed(x.masked_fill(~keep[..., None], 0))
        if self.block is None:
            pooled = (features * keep[..., None]).sum(1) / keep.sum(1, keepdim=True)
        else:
            pooled = self.block(features, src_key_padding_mask=~keep)[:, -1]
        tokens = self.norm(pooled)
        out = tokens.new_zeros(n, k, tokens.size(-1))
        out[active] = tokens
        return out


class TemporalScene(SceneEncoder):
    def __init__(self, mode, width, layers, heads, dropout):
        super().__init__(width, layers, heads, dropout)
        self.agent = History(mode, width, heads, dropout)

    def forward(self, b):
        n = len(b["speed"])
        ego = self.ego(torch.cat([b["ego"].reshape(n, -1), b["times"], b["speed"][:, None]/10], 1))
        agents = self.agent(b["agents"], b["agent_mask"], b["times"])
        points = self.point(b["lanes"]/self.scale(b["lanes"])).amax(2)
        lanes = self.lane(torch.cat([points, b["lane_flags"]], -1))
        tokens = torch.cat([ego[:, None]+self.kind[0], agents+self.kind[1], lanes+self.kind[2]], 1)
        keep = torch.cat([b["agent_mask"].new_ones(n, 1), b["agent_mask"], b["lane_mask"]], 1)
        return self.norm(self.mix(tokens, src_key_padding_mask=~keep))


class TemporalDiffusion(DiffusionPlanner):
    def __init__(self, mode, width=128, layers=3, heads=4, dropout=.1, denoiser_layers=2):
        super().__init__(width, layers, heads, dropout, denoiser_layers)
        self.encoder = TemporalScene(mode, width, layers, heads, dropout)
