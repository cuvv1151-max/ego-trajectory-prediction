"""Multitask fine-tuning and a matched trajectory-only control."""
import sys
import numpy as np
import torch
from torch.nn import functional as F
from experiments.evaluate_multimodal import save
from experiments.train_bc import histories
from experiments.train_distill import blend, objective
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from src.models.intent import IntentNet, intent_class

EPOCHS = 12
LOSS_WEIGHTS = {"traj_only":0., "aux":.15, "balanced":.15}


def targets(d, anchors):
    xy, times = d["poses"][:, :, :2], d["times"]
    speeds, peaks = [], []
    for ids in anchors:
        prev, j = ids[-2:]
        assert j+30 < xy.shape[1]
        dt = times[:, j] - times[:, prev]
        assert np.all(dt > 0)
        speeds.append(np.linalg.norm(xy[:, j] - xy[:, prev], axis=1) / dt)
        peaks.append(np.linalg.norm(xy[:, j:j+31] - xy[:, j:j+1], axis=2).max(1))
    speed = torch.tensor(np.concatenate(speeds), dtype=torch.float32)
    return speed, intent_class(speed, torch.from_numpy(np.concatenate(peaks)))


def train(seed, balanced_only=False):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("train")
    speed, y = targets(d, histories())
    counts = torch.bincount(y, minlength=4)
    assert (counts > 0).all()

    pack = torch.load(OUT / f"distill_data_{seed}.pt", weights_only=True, map_location="cpu")
    init = torch.load(OUT / f"student_{seed}.pt", weights_only=True, map_location="cpu")
    for item in (pack, init):
        assert (item["seed"], item["digest"]) == (seed, verified())
    np.testing.assert_array_equal(d["idx"], pack["idx"].numpy())
    x, prior, pred, teacher, truth = pack["data"]
    assert len(x) == len(y)
    # Cross-check the order of cached histories via the signed-log speed feature.
    torch.testing.assert_close(x[:, 0, 17], speed.log1p(), atol=1e-5, rtol=1e-5)
    rows = []
    print(seed, counts.tolist(), flush=True)
    for name, alpha in LOSS_WEIGHTS.items():
        if balanced_only and name != "balanced":
            continue
        weight = counts.float().reciprocal() if name == "balanced" else counts.float().rsqrt()
        torch.manual_seed(seed)
        net = IntentNet(x.size(-1))
        keys = net.load_state_dict(init["state"], strict=False)
        assert not keys.unexpected_keys and set(keys.missing_keys) == {
            "intent." + k for k in net.intent.state_dict()}
        opt = torch.optim.Adam(net.parameters(), lr=.0005)
        for epoch in range(1, EPOCHS+1):
            totals = np.zeros(2)
            for i in torch.randperm(len(x)).split(256):
                scores, logits = net(x[i], prior[i], speed[i])
                traj = objective(blend(pred[i], scores.softmax(1)), teacher[i], truth[i], .75)
                ce = F.cross_entropy(logits, y[i], weight=weight)
                loss = traj + alpha * ce
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
                opt.step()
                totals += len(i) * np.array([traj.item(), ce.item()])
            rows.append([name, seed, epoch, len(y), alpha, *(totals/len(y))])
        print(rows[-1], flush=True)
        torch.save(dict(seed=seed, digest=verified(), state=net.state_dict(), width=x.size(-1),
                        epochs=EPOCHS, alpha=alpha), OUT / f"intent_{name}_{seed}.pt")
        save(f"intent_train_{name}_{seed}", "model seed epoch examples alpha trajectory_loss weighted_ce",
             rows[-EPOCHS:])


if __name__ == "__main__":
    train(int(sys.argv[1]), "--balanced-only" in sys.argv[2:])
