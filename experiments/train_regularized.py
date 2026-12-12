"""BC-regularized PPO. One process per seed, using the same initial BC actor."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.evaluate_multimodal import save
from experiments.train_bc import EPOCHS, examples
from experiments.train_ppo import OUT, SEEDS, Selector, read_replay, rewards, sample, verified
from src.features.hdmap import read_map
from src.models.lead_policy import LeadActorCritic
from src.models.ppo import update

WEIGHTS = {"reg01": .1, "reg05": .5, "reg10": 1.}
HEADER = "seed model bc_weight update episodes return_mean joint_loss approx_kl clip_fraction bc_nll bc_accuracy"


@torch.no_grad()
def agreement(net, demos):
    x, prior, y = demos
    dist, _ = net(x, prior)
    return -dist.log_prob(y).mean().item(), (dist.logits.argmax(1) == y).float().mean().item()


def train(path, seed):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("train")
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    pack = torch.load(OUT / f"bc_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["seed"], pack["digest"], pack["epochs"], pack["updates"]) == (seed, verified(), EPOCHS, 0)
    with Path("results/bc_ppo_training.csv").open() as f:
        baseline = next(float(r["return_mean"]) for r in csv.DictReader(f)
                        if int(r["seed"]) == seed and int(r["update"]) == 1)
    demos = examples(Selector(layers, d["parent"], seed, variant="ppo_v3"), d)
    assert len(demos[-1]) == 7 * len(d["idx"])
    print(seed, "labels", len(demos[-1]), flush=True)
    order = np.random.default_rng(seed).permutation(len(d["idx"]))
    rows = []
    for name, weight in WEIGHTS.items():
        torch.manual_seed(seed)
        policy = Selector(layers, d["parent"], seed, variant="ppo_v3")
        policy.model = LeadActorCritic(pack["width"])
        policy.model.load_state_dict(pack["state"])
        opt = torch.optim.Adam(policy.model.parameters(), lr=.001)
        generator = torch.Generator().manual_seed(seed + 10000)
        for j, ids in enumerate(np.array_split(order, 6), 1):
            batch = sample(d, ids)
            trace = policy.rollout(batch, "sample")
            reward = rewards(trace, batch, rings, .05)
            ret = reward.sum(0).mean().item()
            if j == 1:
                np.testing.assert_allclose(ret, baseline, atol=1e-6)
            stats = update(policy.model, opt, policy.batch, reward, bc_weight=weight,
                           demos=demos, generator=generator)
            rows.append([seed, name, weight, j, len(ids), ret, *stats, *agreement(policy.model, demos)])
            print(seed, name, j, flush=True)
        torch.save(dict(pack, state=policy.model.state_dict(), updates=6, bc_weight=weight),
                   OUT / f"{name}_{seed}.pt")
        save(f"reg_training_{seed}", HEADER, rows)


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]))
