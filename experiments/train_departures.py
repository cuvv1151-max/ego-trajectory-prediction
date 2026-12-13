"""Train on logged anchors weighted by six-second training replay mistakes."""
import math
import sys
from pathlib import Path
import numpy as np
import torch

from experiments.evaluate_loop import align
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.train_bc import histories
from experiments.train_distill import load_student, blend
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from src.features.hdmap import read_map
from src.models.mined_policy import LowSpeedHead, design

MODES = ("roll_equal", "roll_uniform", "roll_hard")


def departures(hold, xy):
    peak = np.linalg.norm(xy - xy[:, :1], axis=-1).max(1)
    if not np.isfinite(peak).all():
        raise ValueError("Nonfinite replay")
    return hold & (peak >= 2.)


def weights(low, hold, hard):
    if (hard & ~hold).any() or low.shape[1:] != hold.shape:
        raise ValueError("Expected hold episodes and time-major anchors")
    selected = low & hard
    eligible = low & hold
    scale = 2 * selected.sum().item() / max(1, eligible.sum().item())
    return dict(zip(MODES, (low.float(), low.float() + scale * eligible.float(),
                             low.float() + 2 * selected.float())))


def train(path, seed):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("train")
    student = load_student(read_map(path), d["parent"], seed, "student")
    hold = groups(d)["hold"]
    trace = student.rollout(d, "greedy")
    pose = align(trace, d["times"][:, 4:])
    hard = departures(hold, pose[:, :, :2])
    np.savez(OUT / f"departure_train_{seed}.npz", idx=d["idx"], hard=hard, trace=trace)
    pack = torch.load(OUT / f"distill_data_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["seed"], pack["digest"]) == (seed, verified())
    np.testing.assert_array_equal(pack["idx"].numpy(), d["idx"])
    obs, prior, pred, _, truth = pack["data"]
    with np.load(OUT / "lights_train.npz") as z:
        np.testing.assert_array_equal(z["idx"], d["idx"])
        lights = torch.from_numpy(z["features"].reshape(-1, 7))
    shape = (len(histories()), len(hold))
    low = (obs[:, 0, 17] < math.log1p(.5)).view(shape)
    np.testing.assert_array_equal(low[0].numpy(), ~groups(d)["moving"])
    with torch.no_grad():
        scores = student.model(obs, prior)[0].logits
        first = blend(pred[:len(hold)], scores[:len(hold)].softmax(1))
        single = hold & (first.norm(dim=-1).amax(1).numpy() >= 2.)
        terms = design(obs, pred, lights)
    rows = []
    for mode, w in weights(low, torch.from_numpy(hold), torch.from_numpy(hard)).items():
        head = LowSpeedHead()
        opt = torch.optim.Adam(head.parameters(), lr=.03)
        for step in range(101):
            plan = blend(pred, head(scores, terms).softmax(1))
            error = (plan - truth).norm(dim=-1).mean(1)
            loss = (error * w.flatten()).sum() / w.sum() + .001 * head.weight.square().sum()
            if step == 100:
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.save(dict(seed=seed, digest=verified(), method=mode, state=head.state_dict()),
                   OUT / f"{mode}_{seed}.pt")
        rows.append([seed, mode, len(hold), hold.sum(), single.sum(), hard.sum(),
                     (single & hard).sum(), len(set(d["parent"][hard])), int(low.sum()),
                     int(low[:, hard].sum()), w.double().sum().item(), error[low.flatten()].mean().item()])
        print(rows[-1], flush=True)
    save(f"departure_fit_{seed}", "seed model episodes holds single replay both drives_with_errors "
         "anchors hard_anchors total_weight unweighted_ade", rows)


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]))
