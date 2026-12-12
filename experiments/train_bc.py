"""Clone the minimum-ADE candidate on logged training states, then fine-tune."""
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.evaluate_multimodal import save
from experiments.replay_policy import observations
from experiments.train_ppo import OUT, SEEDS, Selector, read_replay, rewards, sample, verified
from src.features.hdmap import read_map
from src.models.bicycle import world_plan
from src.models.lead_policy import LeadActorCritic
from src.models.ppo import update

EPOCHS = 10


def labels(pred, pose, times, positions, anchor):
    grid = times[:, anchor, None] + .5 * np.arange(1, 7)
    assert np.all(grid[:, -1] <= times[:, -1] + .09)
    truth = np.array([np.column_stack([np.interp(g, t, xy[:, j]) for j in range(2)])
                      for g, t, xy in zip(grid, times, positions)])
    world = world_plan(np.repeat(pose, 4, axis=0), pred.reshape(-1, 6, 2))
    err = np.linalg.norm(world.reshape(-1, 4, 6, 2) - truth[:, None], axis=-1).mean(2)
    assert np.isfinite(err).all()
    return torch.from_numpy(err.argmin(1)).long()


def histories():
    frames = list(range(5)) + list(range(9, 35, 5))
    return [frames[i:i+5] for i in range(7)]


def examples(policy, d):
    batches = []
    for ids in histories():
        poses, ts = d["poses"][:, ids], d["times"][:, ids]
        raw, actors = observations(poses, ts, d["boxes"], d["offsets"], ids)
        pred, prior, obs = policy.encode_candidates(poses[:, -1], raw, actors)
        target = labels(pred.numpy(), poses[:, -1], d["times"], d["poses"], ids[-1])
        batches.append((obs, prior, target))
    return [torch.cat(items) for items in zip(*batches)]


def clone(policy, d, seed):
    x, prior, y = examples(policy, d)
    policy.model = LeadActorCritic(x.size(-1))
    opt = torch.optim.Adam(policy.model.parameters(), lr=.001)
    rows = []
    for epoch in range(1, EPOCHS+1):
        for ids in torch.randperm(len(x)).split(256):
            dist, _ = policy.model(x[ids], prior[ids])
            loss = -dist.log_prob(y[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.model.parameters(), .5, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            dist, _ = policy.model(x, prior)
            rows.append([seed, epoch, len(y), -dist.log_prob(y).mean().item(),
                         (prior.argmax(1)==y).float().mean().item(),
                         (dist.logits.argmax(1)==y).float().mean().item()])
    print("bc", rows[-1], flush=True)
    return rows, x.size(-1)


def checkpoint(policy, seed, width, updates):
    method = "bc_ppo" if updates else "bc"
    torch.save(dict(state=policy.model.state_dict(), seed=seed, digest=verified(),
                    width=width, epochs=EPOCHS, updates=updates),
               OUT / f"{method}_{seed}.pt")


def train(path):
    torch.set_num_threads(3)
    d = read_replay("train")
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    bc_rows, rl_rows = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        policy = Selector(layers, d["parent"], seed, variant="ppo_v3")
        rows, width = clone(policy, d, seed)
        bc_rows.extend(rows)
        checkpoint(policy, seed, width, 0)
        save("bc_training", "seed epoch examples nll prior_accuracy train_accuracy", bc_rows)
        # Match the V3 sampler RNG state after initializing the same architecture.
        torch.manual_seed(seed)
        sampler = Selector(layers, d["parent"], seed, variant="ppo_v3")
        sampler.model = LeadActorCritic(width)
        sampler.model.load_state_dict(policy.model.state_dict())
        opt = torch.optim.Adam(sampler.model.parameters(), lr=.001)
        order = np.random.default_rng(seed).permutation(len(d["idx"]))
        for j, ids in enumerate(np.array_split(order, 6), 1):
            batch = sample(d, ids)
            trace = sampler.rollout(batch, "sample")
            reward = rewards(trace, batch, rings, .05)
            stats = update(sampler.model, opt, sampler.batch, reward)
            rl_rows.append([seed, j, len(ids), reward.sum(0).mean().item(), *stats])
            print("ppo", seed, j, flush=True)
        checkpoint(sampler, seed, width, 6)
        save("bc_ppo_training", "seed update episodes return_mean loss approx_kl clip_fraction", rl_rows)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
