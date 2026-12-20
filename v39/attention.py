"""V3.9c. Segment attention before the existing self-attention scene mixer."""
import torch
from torch import nn

from src.models.v2_diffusion import DiffusionPlanner
from v3.temporal import TemporalScene
from v39.geometry import relations


class AgentLaneAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        if heads <= 0 or width <= 0 or width % heads:
            raise ValueError("Expected whole attention heads")
        self.heads = heads
        self.depth = width // heads
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2*width)
        self.bias = nn.Linear(4, heads, bias=False)
        self.out = nn.Linear(width + 4*heads, width)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("scale", torch.tensor([.25, .25, 1., 1.]))

    def forward(self, agents, lanes, rel, *, return_weights=False):
        n, k, width = agents.shape
        m = lanes.size(1)
        if not k or not m:
            if return_weights:
                return agents, agents.new_zeros(n, self.heads, k, m)
            return agents
        q = self.query(agents).view(n, k, self.heads, self.depth).transpose(1, 2)
        key, value = self.kv(lanes).view(n, m, 2, self.heads, self.depth).permute(2,0,3,1,4)
        geometry = rel.features * self.scale
        scores = (q @ key.transpose(-2,-1)) * self.depth**-.5
        scores = scores + self.bias(geometry).permute(0,3,1,2)
        # No all-minus-infinity softmax. Empty rows have exactly zero mass.
        mask = rel.valid[:,None]
        scores = scores.masked_fill(~mask, -torch.inf)
        scores = scores.masked_fill(~rel.matched[:,None,:,None], 0.)
        weights = scores.softmax(-1).masked_fill(~mask, 0.)
        context = (weights @ value).transpose(1,2).reshape(n,k,width)
        # With one valid segment, softmax alone cannot convey relative geometry.
        spatial = (weights.transpose(1,2) @ geometry).flatten(2)
        update = self.dropout(self.out(torch.cat((context,spatial),-1)))
        fused = torch.where(rel.matched[...,None], agents+update, agents)
        return (fused, weights) if return_weights else fused


class MapScene(TemporalScene):
    def __init__(self, width, layers, heads, dropout):
        super().__init__("attention", width, layers, heads, dropout)
        self.cross = AgentLaneAttention(width, heads, dropout)

    def forward(self, b):
        n = len(b["speed"])
        ego = self.ego(torch.cat([b["ego"].reshape(n,-1), b["times"], b["speed"][:,None]/10],1))
        agents = self.agent(b["agents"], b["agent_mask"], b["times"])
        valid = b["lane_mask"]
        lines = b["lanes"].masked_fill(~valid[...,None,None],0.)
        flags = b["lane_flags"].masked_fill(~valid[...,None],0.)
        points = self.point(lines/self.scale(lines)).amax(2)
        lanes = self.lane(torch.cat([points,flags],-1))
        agents = self.cross(agents,lanes,relations(b))
        tokens = torch.cat([ego[:,None]+self.kind[0], agents+self.kind[1], lanes+self.kind[2]],1)
        keep = torch.cat([valid.new_ones(n,1), b["agent_mask"], valid],1)
        return self.norm(self.mix(tokens,src_key_padding_mask=~keep))


class MapDiffusion(DiffusionPlanner):
    """Same training loss, sampling and token layout as TemporalDiffusion."""
    def __init__(self, width=128, layers=3, heads=4, dropout=.1, denoiser_layers=2):
        super().__init__(width,layers,heads,dropout,denoiser_layers)
        self.encoder = MapScene(width,layers,heads,dropout)
