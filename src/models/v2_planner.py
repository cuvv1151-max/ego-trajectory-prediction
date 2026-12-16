"""Scene encoder and imitation planner for v2 (docs/v2_plan.md, phase P1).

Tokens: one for the ego, one per vehicle slot and one per lane segment slot, all in the current
ego frame (src/datasets/scene_context.py). A Transformer encoder mixes them; the ego token's
output predicts the six positions of a 3 s plan. Vehicles and lanes carry no slot position, so
the output does not depend on slot order, and empty slots are masked out.
"""
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from src.datasets.scene_context import lane_points

LANE_FLAGS = 4  # connector, red, green, on route
ROUTE_FLAG = 3


def mlp(*sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers[:-1])


class SceneEncoder(nn.Module):
    def __init__(self, width=128, layers=3, heads=4, dropout=.1):
        super().__init__()
        self.ego = mlp(5*4 + 5 + 1, width, width)
        self.agent = mlp(5*7, width, width)
        self.point = mlp(4, width//2, width)
        self.lane = mlp(width + LANE_FLAGS, width, width)
        self.kind = nn.Parameter(torch.zeros(3, width))
        block = nn.TransformerEncoderLayer(width, heads, 2*width, dropout, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, b):
        n = len(b["speed"])
        ego = self.ego(torch.cat([b["ego"].reshape(n, -1), b["times"], b["speed"][:, None]/10], 1))
        agents = self.agent((b["agents"]/self.scale(b["agents"])).reshape(n, b["agents"].shape[1], -1))
        points = self.point(b["lanes"]/self.scale(b["lanes"])).amax(2)
        lanes = self.lane(torch.cat([points, b["lane_flags"]], -1))
        tokens = torch.cat([ego[:, None] + self.kind[0], agents + self.kind[1], lanes + self.kind[2]], 1)
        pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=ego.device),
                         ~b["agent_mask"], ~b["lane_mask"]], 1)
        return self.norm(self.mix(tokens, src_key_padding_mask=pad))

    @staticmethod
    def scale(x):
        """Positions in tens of metres; headings, sizes and flags unchanged."""
        s = torch.ones(x.shape[-1], device=x.device)
        s[:2] = 10
        return s


class RegressionPlanner(nn.Module):
    """Deterministic head: the ego token predicts six (x, y) positions in metres."""

    def __init__(self, width=128, layers=3, heads=4, dropout=.1):
        super().__init__()
        self.encoder = SceneEncoder(width, layers, heads, dropout)
        self.head = mlp(width, width, 12)

    def forward(self, b):
        return self.head(self.encoder(b)[:, 0]).reshape(-1, 6, 2)*10


def segment_table(path):
    with np.load(path) as z:
        return SimpleNamespace(points=z["points"], heading=z["heading"], sha256=str(z["sha256"]))


def merge_tables(tables):
    """One segment table for samples from several cities (P2). tables maps city to table.

    Returns the merged table and the row offset of each city; a sample's segment rows are shifted
    by its city's offset, so lane_points reads the same points as from the city's own table."""
    offsets, at = {}, 0
    for place, table in tables.items():
        offsets[place] = at
        at += len(table.points)
    merged = SimpleNamespace(points=np.concatenate([t.points for t in tables.values()]),
                             heading=np.concatenate([t.heading for t in tables.values()]),
                             sha256={place: t.sha256 for place, t in tables.items()})
    return merged, offsets


def mirror(b, target, flip):
    """Reflect the scenes of the rows where flip is True across the ego's heading (P2).

    In the ego frame this negates y and the sine of every heading, for the ego history, vehicles,
    lane points and the target plan. Flags, sizes, times and speed do not change. A right-hand
    traffic scene becomes a left-hand one. Unused slots are zero and stay zero."""
    sign = 1 - 2*flip.to(torch.float32)
    out = dict(b)
    for key in ("ego", "agents", "lanes"):
        x = b[key]
        factor = torch.ones(len(x), x.shape[-1], device=x.device)
        factor[:, 1] = factor[:, 3] = sign.to(x.device)
        out[key] = x*factor.reshape(len(x), *([1]*(x.dim() - 2)), x.shape[-1])
    factor = torch.ones(len(target), 2, device=target.device)
    factor[:, 1] = sign.to(target.device)
    return out, target*factor[:, None]


def used_slots(mask):
    """Slots up to the last one any row uses; at least one."""
    used = np.flatnonzero(mask.any(0))
    return max(1, used[-1] + 1 if len(used) else 1)


def batch(samples, rows, table, route=True, trim=True):
    """Tensors for the given sample rows. route=False zeroes the on-route flag (route-free variant).

    trim drops trailing slots that no row of the batch uses; those slots are masked anyway, so
    the model output is the same and the batch is cheaper.
    """
    agent_mask = samples["agent_mask"][rows]
    segments = samples["segments"][rows].astype(np.int64)
    k = used_slots(agent_mask) if trim else agent_mask.shape[1]
    m = used_slots(segments >= 0) if trim else segments.shape[1]
    segments = segments[:, :m]
    flags = samples["lane_flags"][rows][:, :m].astype(np.float32)
    if not route:
        flags[..., ROUTE_FLAG] = 0
    out = dict(ego=samples["ego"][rows], times=samples["times"][rows], speed=samples["speed"][rows],
               agents=samples["agents"][rows][:, :k], agent_mask=agent_mask[:, :k],
               lanes=lane_points(table, segments, samples["pose"][rows]), lane_flags=flags,
               lane_mask=segments >= 0)
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}


def token_count(samples):
    return samples["agent_mask"].sum(1) + (samples["segments"] >= 0).sum(1)


def batches(rng, count, size, chunk=32):
    """Shuffled batches of rows; within each chunk of size*chunk rows, rows with similar token
    counts share a batch, so trimming leaves little padding."""
    order = rng.permutation(len(count))
    out = []
    for c in range(0, len(order), size*chunk):
        part = order[c:c + size*chunk]
        part = part[np.argsort(count[part], kind="stable")]
        out += [part[j:j + size] for j in range(0, len(part), size)]
    return [out[j] for j in rng.permutation(len(out))]


def displacement(pred, target):
    """Per-sample ADE and FDE in metres."""
    dist = torch.linalg.norm(pred - target, dim=-1)
    return dist.mean(1), dist[:, -1]


FIELDS = ("ego", "times", "speed", "agents", "agent_mask", "lanes", "lane_flags", "lane_mask")


def resident(samples, table, route=True, device="cpu", chunk=4096):
    """Every sample as tensors on device, with lanes rebuilt once; take() then slices batches
    without going back to NumPy. Used for GPU training, where per-batch NumPy work would
    leave the GPU idle."""
    n = len(samples["target"])
    out = {k: [] for k in FIELDS + ("target",)}
    for start in range(0, n, chunk):
        part = batch(samples, np.arange(start, min(n, start + chunk)), table, route, trim=False)
        part["target"] = torch.from_numpy(samples["target"][start:start + chunk])
        for k, v in part.items():
            out[k].append(v.to(device))
    return {k: torch.cat(v) for k, v in out.items()}


def take(tensors, rows):
    """The batch for rows (a LongTensor on the tensors' device), trimmed like batch()."""
    b = {k: tensors[k][rows] for k in FIELDS}

    def used(mask):
        slots = mask.any(0).nonzero()
        return max(1, int(slots[-1]) + 1) if len(slots) else 1

    k, m = used(b["agent_mask"]), used(b["lane_mask"])
    for key in ("agents", "agent_mask"):
        b[key] = b[key][:, :k]
    for key in ("lanes", "lane_flags", "lane_mask"):
        b[key] = b[key][:, :m]
    return b, tensors["target"][rows]


def predict(model, samples, table, route, size=1024):
    """Plans for every sample, in sample order; rows are grouped by token count for speed."""
    model.eval()
    device = next(model.parameters()).device
    order = np.argsort(token_count(samples), kind="stable")
    out = np.zeros(samples["target"].shape, np.float32)
    with torch.no_grad():
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            b = {k: v.to(device) for k, v in batch(samples, rows, table, route).items()}
            out[rows] = model(b).cpu().numpy()
    return out
