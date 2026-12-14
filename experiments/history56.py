"""Frozen Boston replay, passive instrumentation and two single-factor probes."""
import sys
from pathlib import Path
import numpy as np
import torch

from experiments.history55 import (Dynamic, inputs, DIR, SEEDS, digest, METRICS,
    features, choose, scores, history, context, run, stats)
from src.models.bicycle import world_plan, pursuit, step, DT

MODES = ("base", "persist", "preview")


def update_hold(trigger, low, remaining):
    # Current decision plus two more. A speed exit clears any hold.
    count = np.where(low, np.where(trigger, 3, remaining), 0)
    return count > 0, np.maximum(count-1, 0)


def target(plan, active, mode):
    out = plan.copy()
    if mode == "preview":
        # Equivalent 1 s displacement at the mean velocity to the 1.5 s point.
        out[active, 1] = plan[active, 2]/1.5
    return out


class Probe(Dynamic):
    def reset(self, variant):
        self.variant = variant
        self.remaining = 0
        self.active, self.plans, self.probs, self.triggers = [], [], [], []

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        x = features(raw)
        active = choose(x, self.gate, self.name)
        self.triggers.append(active)
        self.probs.append(scores(x, self.gate, self.name))
        if self.variant == "persist":
            active, self.remaining = update_hold(active, x[:, 0] < .5, self.remaining)
        self.active.append(active)
        seq, prior = history(raw)
        ctx = context(raw, actors, pose, prior, self.layers, self.lengths)
        a, b = [net(seq, prior, ctx)[0].numpy() for net in self.models]
        local = np.where(active[:, None, None], b, a)
        self.plans.append(local)
        return target(local, active, self.variant)


def controls(trace, plans):
    commands, goals = [], []
    for tick in range(60):
        state = trace[:, tick]
        if tick % 5 == 0:
            plan = world_plan(state[:, :3], plans[:, tick//5])
        elapsed = tick % 5 * DT
        cmd = pursuit(state, plan, elapsed)
        np.testing.assert_allclose(step(state, cmd), trace[:, tick+1], atol=1e-9, rtol=0)
        commands.append(cmd[:, 0])
        goals.append(state[:, 3] + .5*(1-elapsed)*cmd[:, 0])
    return np.stack(commands, 1), np.stack(goals, 1)


def evaluate(seed, path):
    assert seed in SEEDS
    gate, d = inputs()
    policy = Probe(gate, seed, path, "lead")
    rings = list(policy.layers[1].values()) + policy.layers[2]
    for mode in MODES:
        policy.reset(mode)
        trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        values = stats(trace, d, rings)
        plans = np.stack(policy.plans, 1)
        active = np.stack(policy.active, 1)
        out = dict(split=digest(), T=d["T"], seed=seed, mode=mode, active=active,
                   trigger=np.stack(policy.triggers, 1), prob=np.stack(policy.probs, 1),
                   **{k:values[k] for k in METRICS})
        if mode == "base":
            with np.load(DIR/f"h55_lead_{seed}.npz") as old:
                assert old["split"].item() == digest()
                np.testing.assert_array_equal(old["T"], d["T"])
                np.testing.assert_array_equal(old["active"].T, active)
                for k in METRICS:
                    np.testing.assert_array_equal(values[k], old[k])
            cmd, goal = controls(trace, plans)
            out.update(plans=plans, trace=trace, cmd=cmd, goal=goal)
        np.savez(DIR/f"h56_{mode}_{seed}.npz", **out)
        print(seed, mode, values["mean_error"].mean(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    evaluate(int(sys.argv[2]), Path(sys.argv[1]))
