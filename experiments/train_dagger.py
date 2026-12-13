"""Two low-speed DAgger rounds and an equal-budget logged-state control."""
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.closed_loop import run
from experiments.ensemble_replay import Ensemble
from experiments.evaluate_multimodal import save
from experiments.train_distill import ade, blend, load_student, objective
from experiments.train_ppo import OUT, SEEDS, read_replay, sample, verified
from src.features.hdmap import read_map
from src.models.consensus import combine

ROUNDS = 2
STEPS = 120
HEADER = "seed method round episodes new_states pool steps teacher_ade_before teacher_ade_after"


def slow_ids(poses, times):
    speed = np.linalg.norm(poses[:, 4, :2] - poses[:, 3, :2], axis=1) / (times[:, 4] - times[:, 3])
    return np.flatnonzero(speed < .5)


def take(data, idx):
    return tuple(x[idx] for x in data)


def join(parts):
    return tuple(torch.cat(items) for items in zip(*parts, strict=True))


class Collector:
    def __init__(self, teacher, net, seed, late=False):
        self.window = range(7, 12) if late else range(1, 7)
        self.teacher = teacher
        self.net = net
        self.member = list(SEEDS).index(seed)
        self.step = 0
        self.examples = []

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        # Only the student controls the vehicle. The other policies label its states.
        source = self.teacher.members[self.member]
        pred, prior, obs = source.encode_candidates(pose, raw, actors)
        plan = blend(pred, self.net(obs, prior)[0].probs)
        if self.step in self.window:
            chosen = []
            for i, policy in enumerate(self.teacher.members):
                if i == self.member:
                    logits = policy.model(obs, prior)[0].logits
                    chosen.append(pred[torch.arange(len(pred)), logits.argmax(1)].numpy())
                else:
                    chosen.append(policy.plan("greedy", pose, raw, actors))
            target = combine(np.stack(chosen, 1), "medoid")
            self.examples.append((obs, prior, pred, torch.from_numpy(target)))
        self.step += 1
        return plan.numpy()


def predict(net, batch):
    x, prior, pred = batch[:3]
    return blend(pred, net(x, prior)[0].probs)


@torch.no_grad()
def error(net, data):
    return ade(predict(net, data), data[3]).item()


def optimize(net, opt, original, extra, seed):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        a = take(original, torch.randint(len(original[0]), (128,), generator=gen))
        b = take(extra, torch.randint(len(extra[0]), (128,), generator=gen))
        loss = .5 * objective(predict(net, a), a[3], a[4], .75) + .5 * ade(predict(net, b), b[3])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
        opt.step()


def train(path, seed, late=False):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("train")
    ids = slow_ids(d["poses"], d["times"])
    low = sample(d, ids)
    pack = torch.load(OUT / f"distill_data_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["digest"], pack["seed"]) == (verified(), seed)
    np.testing.assert_array_equal(pack["idx"].numpy(), d["idx"])
    original = pack["data"]
    n = len(d["idx"])
    assert len(original[0]) == 7 * n
    logged = take(original[:4], np.concatenate([ids + i*n for i in range(1, 7)]))
    layers = read_map(path)
    teacher = Ensemble(layers, d["parent"][ids])
    student = load_student(layers, d["parent"], seed, "student").model
    models = {"late":student} if late else {"dagger":student, "repeat":deepcopy(student)}
    prefix = "late" if late else "dagger"
    opts = {k:torch.optim.Adam(v.parameters(), lr=.0003) for k, v in models.items()}
    collected, rows = [], []
    print(seed, "low-speed training episodes", len(ids), flush=True)
    for r in range(1, ROUNDS + 1):
        collector = Collector(teacher, student.eval(), seed, late)
        run(collector, "greedy", low["poses"][:, :5], low["times"][:, :5], low["boxes"], low["offsets"])
        assert collector.step == 12 and len(collector.examples) == len(collector.window)
        current = join(collector.examples)
        collected.append(current)
        for key, net in models.items():
            extra = join(collected if key != "repeat" else [logged] * r)
            before = error(net, current)
            optimize(net.train(), opts[key], original, extra, seed + 1000*r)
            after = error(net.eval(), current)
            rows.append([seed, key, r, len(ids), len(current[0]) if key != "repeat" else 0,
                         len(extra[0]), STEPS, before, after])
            print(rows[-1], flush=True)
            torch.save(dict(state=net.state_dict(), seed=seed, digest=verified(), method=key,
                            round=r, width=original[0].size(-1)), OUT / f"{key}_r{r}_{seed}.pt")
        save(f"{prefix}_training_{seed}", HEADER, rows)


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]), "--late" in sys.argv[3:])
