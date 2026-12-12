"""Offline, development-only candidate diagnostics. Never use for training."""
import sys
from pathlib import Path
import numpy as np
import torch

from experiments.evaluate_progress import groups
from experiments.train_ppo import OUT, SEEDS, Selector, read_replay, sample, verified
from src.features.hdmap import read_map
from src.models.bicycle import world_plan
from src.models.lead_policy import LeadActorCritic


def targets(times, poses):
    # Last recorded position is held for up to 90 ms at the right edge.
    grid = np.arange(1, 13) * .5
    assert np.all(np.diff(times, axis=1) > 0) and np.all(times[:, -1] >= 5.91)
    return np.array([np.column_stack([np.interp(grid, t, p[:, j]) for j in range(2)])
                     for t, p in zip(times, poses)])


def choices(world, truth, tick, action, rule):
    n = min(6, 12 - tick)
    error = np.linalg.norm(world[:, :, :n] - truth[:, None, tick:tick+n], axis=-1)
    ade = error.mean(2)
    if rule == "oracle":
        return ade.argmin(1), ade
    if rule == "v3":
        return action, ade
    raise ValueError(rule)


class Probe(Selector):
    def select(self, pose, pred, action):
        local = pred.numpy()
        world = world_plan(np.repeat(pose, 4, axis=0), local.reshape(-1, 6, 2))
        world = world.reshape(len(pose), 4, 6, 2)
        pick, ade = choices(world, self.truth, len(self.log), action.numpy(), self.rule)
        self.log.append((world, pick, ade))
        return local[np.arange(len(pose)), pick]


def main(path):
    torch.set_num_threads(3)
    d = read_replay("dev")
    masks = groups(d)
    ids = np.flatnonzero(masks["start"] | masks["hold"])
    data = sample(d, ids)
    truth = targets(data["times"][:, 4:], data["poses"][:, 4:])
    layers = read_map(path)
    for seed in SEEDS:
        pack = torch.load(OUT / f"ppo_v3_{seed}.pt", weights_only=True, map_location="cpu")
        assert (pack["seed"], pack["digest"], pack["updates"]) == (seed, verified(), 6)
        net = LeadActorCritic(pack["width"])
        net.load_state_dict(pack["state"])
        probe = Probe(layers, d["parent"][ids], seed, net.eval(), "ppo_v3")
        probe.truth = truth
        priors = []
        def capture(module, inputs, output):
            priors.append(inputs[1].argmax(1).numpy())
        hook = net.register_forward_hook(capture)
        result = dict(idx=d["idx"][ids], truth=truth)
        for rule in ("v3", "oracle"):
            probe.rule, probe.log = rule, []
            trace = probe.rollout(data, "greedy")
            result[rule] = trace
            if rule == "v3":
                hook.remove()
                result["prior_pick"] = np.stack(priors, axis=1)
                with np.load(OUT / f"ppo_v3_dev_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["idx"], d["idx"])
                    np.testing.assert_allclose(trace, z["trace"][ids], atol=1e-4)
                for key, values in zip(("world", "pick", "ade"), zip(*probe.log)):
                    result[key] = np.stack(values, axis=1)
            print(seed, rule, len(ids), flush=True)
        np.savez(OUT / f"oracle_{seed}.npz", **result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
