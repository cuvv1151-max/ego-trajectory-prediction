"""The diffusion planner of G as an ONNX graph (deploy/plan.md).

    python -m deploy.graph [SEED ...]     # artifacts/deploy/planner_SEED.onnx and direct_SEED.onnx

Both graphs return the sixteen plans of DiffusionPlanner.sample in metres, given the starting noise.

- Direct is that function as it stands, for any number of scenes, with masks for empty slots.
- Single plans one scene whose empty slots have been removed, with the same mathematics in fewer operations. It needs
  no masks. Whatever depends only on the scene and the noise level, such as the scales of the adaptive layer norms, is
  computed once for all samples and all ten steps. States stay two-dimensional, (points, width), which keeps
  transposes out of the denoising steps.
"""
import hashlib
import json
import logging
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models.v2_diffusion import STEPS, alpha_bar, embed

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO/"artifacts/deploy"
SAMPLES, SEEDS, OPSET = 16, (17, 37, 73), 23
DIRECT = ("ego", "times", "speed", "agents", "agent_mask", "lanes", "lane_flags", "lane_mask", "noise")
SINGLE = ("ego", "times", "speed", "agents", "lanes", "lane_flags", "noise")


def schedule(steps=STEPS):
    """Noise levels, and the weights of the predicted clean plan and of the noisy plan in each DDIM step.

    A step of DiffusionPlanner.sample, sqrt(a')*x0 + sqrt(1 - a')*(x - sqrt(a)*x0)/sqrt(1 - a), is clean*x0 + keep*x.
    The last step returns x0."""
    grid = torch.linspace(1, 0, steps + 1)
    a, after = alpha_bar(grid[:-1]), alpha_bar(grid[1:])
    keep = ((1 - after)/(1 - a)).sqrt()
    clean = after.sqrt() - keep*a.sqrt()
    clean[-1], keep[-1] = 1, 0
    return grid[:-1], clean.tolist(), keep.tolist()


class Direct(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        levels, self.clean, self.keep = schedule()
        self.levels = levels.tolist()

    def forward(self, ego, times, speed, agents, agent_mask, lanes, lane_flags, lane_mask, noise):
        m, samples = self.model, noise.shape[1]
        scene = m.scene(dict(ego=ego, times=times, speed=speed, agents=agents, agent_mask=agent_mask, lanes=lanes,
                             lane_flags=lane_flags, lane_mask=lane_mask))
        x = noise.reshape(-1, 6, 2)
        for level, clean, keep in zip(self.levels, self.clean, self.keep):
            x = clean*m.denoise(x, torch.full((x.shape[0],), level), scene, samples) + keep*x
        return (x*m.std + m.mean).reshape(-1, samples, 6, 2)


def attend(q, k, v, heads):
    """Attention over (1 or samples, length, width), one ONNX node."""
    return torch.onnx.ops.attention(q, k, v, q_num_heads=heads, kv_num_heads=heads)[0]


class Single(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model, self.width = model, model.width
        self.heads = model.blocks[0].cross.heads
        levels, self.clean, self.keep = schedule()
        with torch.no_grad():
            self.register_buffer("levels", model.level(embed(levels, model.width)))
            self.register_buffer("position", model.position.repeat(SAMPLES, 1))

    def mix(self, h, layer, groups):
        """An nn.MultiheadAttention within each of the groups that share the rows of h, (rows, width), equally."""
        qkv = F.linear(h, layer.in_proj_weight, layer.in_proj_bias).reshape(groups, -1, 3*self.width)
        return layer.out_proj(attend(*qkv.chunk(3, -1), self.heads).reshape(-1, self.width))

    def tokens(self, ego, times, speed, agents, lanes, lane_flags):
        """SceneEncoder.forward for one scene, without masks: (1 + vehicles + lanes, width)."""
        e = self.model.encoder
        first = e.ego(torch.cat([ego.reshape(1, 20), times.reshape(1, 5), speed.reshape(1, 1)/10], 1))
        vehicles = e.agent((agents/e.scale(agents)).reshape(-1, 35))
        points = e.point((lanes/e.scale(lanes)).reshape(-1, 4)).reshape(-1, 10, self.width).amax(1)
        t = torch.cat([first + e.kind[0], vehicles + e.kind[1], e.lane(torch.cat([points, lane_flags], 1)) + e.kind[2]])
        for layer in e.mix.layers:
            t = t + self.mix(layer.norm1(t), layer.self_attn, 1)
            t = t + layer.linear2(F.relu(layer.linear1(layer.norm2(t))))
        return e.norm(t)

    def forward(self, ego, times, speed, agents, lanes, lane_flags, noise):
        m, w = self.model, self.width
        t = self.tokens(ego, times, speed, agents, lanes, lane_flags)
        memory = [block.cross.kv(t)[None].chunk(2, -1) for block in m.blocks]
        c = self.levels + m.context(t[:1])
        scales = [block.modulation(c).reshape(-1, w).split(1) for block in m.blocks]
        final = m.final(c).reshape(-1, w).split(1)
        x = noise.reshape(-1, 2)
        for i, (clean, keep) in enumerate(zip(self.clean, self.keep)):
            h = m.point(x) + self.position
            for block, (k, v), scale in zip(m.blocks, memory, scales):
                shift1, scale1, gate1, shift2, scale2, gate2 = scale[6*i:6*i + 6]
                h = h + gate1*self.mix(block.norm1(h)*(1 + scale1) + shift1, block.attn, SAMPLES)
                q = block.cross.query(block.norm2(h)).reshape(1, -1, w)
                h = h + block.cross.out(attend(q, k, v, self.heads).reshape(-1, w))
                h = h + gate2*block.ff(block.norm3(h)*(1 + scale2) + shift2)
            x0 = m.out(m.norm(h)*(1 + final[2*i + 1]) + final[2*i])
            x = x0 if i == len(self.clean) - 1 else clean*x0 + keep*x
        return x.reshape(-1, 6, 2)*m.std + m.mean


def export(model, path, direct=False, **about):
    """Write the graph of a trained planner to path, with the facts in about as its metadata."""
    import onnx
    graph = (Direct if direct else Single)(model).eval()
    k, m, n = (torch.export.Dim(name) for name in ("vehicles", "lanes", "scenes"))
    x = dict(ego=torch.zeros(5, 4), times=torch.zeros(5), speed=torch.zeros(1), agents=torch.zeros(3, 5, 7),
             lanes=torch.zeros(7, 10, 4), lane_flags=torch.zeros(7, 4), noise=torch.zeros(SAMPLES, 6, 2))
    free = dict(ego=None, times=None, speed=None, agents={0: k}, lanes={0: m}, lane_flags={0: m}, noise=None)
    if direct:
        x = dict({name: torch.stack([v, v]) for name, v in x.items()}, speed=torch.zeros(2),
                 agent_mask=torch.ones(2, 3, dtype=torch.bool), lane_mask=torch.ones(2, 7, dtype=torch.bool))
        free = dict({name: {0: n} for name in x}, agents={0: n, 1: k}, agent_mask={0: n, 1: k}, lanes={0: n, 1: m},
                    lane_flags={0: n, 1: m}, lane_mask={0: n, 1: m})
    names = DIRECT if direct else SINGLE
    fast, level = torch.backends.mha.get_fastpath_enabled(), logging.root.manager.disable
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        logging.disable(logging.WARNING)
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            program = torch.export.export(graph, tuple(x[name] for name in names), strict=direct,
                                          dynamic_shapes={name: free[name] for name in names})
            program = torch.onnx.export(program, input_names=list(names), output_names=["plans"], dynamo=True,
                                        opset_version=20 if direct else OPSET, external_data=False, verbose=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
        logging.disable(level)
    proto = program.model_proto
    for node in proto.graph.node:  # source lines with local paths, more than a tenth of the file
        node.doc_string = ""
        del node.metadata_props[:]
    onnx.helper.set_model_props(proto, {key: str(value) for key, value in about.items()})
    onnx.checker.check_model(proto)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(proto, path)
    return path


def locked_model(seed):
    """G's planner for a seed, checked against the round 9 lock, and the fingerprint of its weights."""
    from src.simulation.v2_policy import load_model
    path = REPO/f"artifacts/v2/p2_D_route_{seed}.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lock = json.loads((REPO/"results/round9_lock.json").read_text(encoding="utf-8"))
    if lock["files"][f"artifacts/v2/{path.name}"] != digest:
        raise SystemExit(f"{path.name} is not the model that round 9 locked")
    model, saved = load_model(path)
    assert (saved["seed"], saved["variant"]) == (seed, "route")
    return model, digest


def model_file(seed, direct=False):
    return FOLDER/f"{'direct' if direct else 'planner'}_{seed}.onnx"


def main(seeds):
    import onnx
    for seed in seeds:
        model, digest = locked_model(seed)
        for direct in (False, True):
            path = model_file(seed, direct)
            if not path.exists():
                export(model, path, direct, seed=seed, weights_sha256=digest, samples=SAMPLES, steps=STEPS)
            proto = onnx.load(path)
            if {p.key: p.value for p in proto.metadata_props}["weights_sha256"] != digest:
                raise SystemExit(f"{path.name} comes from other weights; delete it and export again")
            print(f"{path.name}: {len(proto.graph.node)} nodes, {path.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or SEEDS)
