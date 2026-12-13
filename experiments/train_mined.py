"""Refit a low-speed head with and without extra weight on false starts."""
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.evaluate_multimodal import save
from experiments.train_distill import load_student, blend
from experiments.train_ppo import OUT, SEEDS, verified
from src.features.hdmap import read_map
from src.models.mined_policy import LowSpeedHead, design

MODES = ("mined", "hard_hold")


def fit(layers, seed):
    with np.load(OUT / "mined_events.npz") as z:
        mined = dict(z)
    ids = mined["idx"]
    with np.load(OUT / "train.npz") as d, np.load(OUT / "poses_train.npz") as p:
        for cache in (d, p):
            np.testing.assert_array_equal(cache["T"][ids], mined["T"])
        np.testing.assert_array_equal(d["parent"][ids], mined["parent"])
        poses, x, actors = p["poses"][ids], d["X"][ids], d["A"][ids]
        truth = torch.tensor(d["Y"][ids], dtype=torch.float32)
    policy = load_student(layers, mined["parent"], seed, "student")
    with torch.no_grad():
        pred, prior, obs = policy.encode_candidates(poses, x, actors)
        scores = policy.model(obs, prior)[0].logits
        terms = design(obs, pred, torch.from_numpy(mined["lights"]))
        plan = blend(pred, scores.softmax(1))
        crossing = plan.norm(dim=-1).amax(1) >= 2.
        hold = torch.from_numpy(mined["hold"])
        hard = hold & crossing
        low = torch.from_numpy(~mined["red_stop"])
        assert low.sum().item() == sum(mined[k].sum() for k in ("start", "hold", "creep"))
        torch.testing.assert_close(obs[:, 0, 17], torch.tensor(
            np.log1p(np.linalg.norm(x[:, 6:8], axis=1)/x[:, 11]), dtype=torch.float32))
        print(seed, "hard holds", hard.sum().item(), flush=True)
    np.savez(OUT / f"mined_hard_{seed}.npz", idx=ids[hard.numpy()])
    pred = pred.clone()  # Frozen inference tensors must be copied before backward.
    rows = []
    for mode in MODES:
        head = LowSpeedHead()
        opt = torch.optim.Adam(head.parameters(), lr=.03)
        weights = low.float() + (2 * hard.float() if mode == "hard_hold" else 0)
        for step in range(101):
            output = blend(pred, head(scores, terms).softmax(1))
            error = (output - truth).norm(dim=-1).mean(1)
            if step in (0, 100):
                hits = (output.norm(dim=-1).amax(1) >= 2.).detach()
                for key in ("start", "hold", "creep", "green_start", "lead_start", "red_stop", "junction_creep"):
                    g = torch.from_numpy(mined[key])
                    rows.append([seed, mode, step, key, int(g.sum()), int(hits[g].sum()),
                                 error[g].mean().item()])
            if step == 100:
                break
            loss = (weights * error).sum()/weights.sum() + .001 * head.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.save(dict(seed=seed, digest=verified(), method=mode, state=head.state_dict()),
                   OUT / f"{mode}_{seed}.pt")
    save(f"mining_fit_{seed}", "seed model step subset examples reaches_2m train_ade", rows)


if __name__ == "__main__":
    torch.set_num_threads(3)
    assert int(sys.argv[2]) in SEEDS
    fit(read_map(Path(sys.argv[1])), int(sys.argv[2]))
