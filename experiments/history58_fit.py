"""Four drive-disjoint out-of-fold predictions for calibration and mining."""
import sys
import numpy as np
import torch

from experiments.neighbor_cache import DIR, TRAIN, SEEDS, load, digest
from src.evaluation.replay import groups
from src.features.observations import observations
from src.features.start import features, initial_features
from src.models.start_gate import sigmoid
from src.training.start import train_expert


def prepare():
    seen, folds, holds, rows, starts = set(), [], [], [], []
    for f, part in enumerate(TRAIN):
        d = load(part)
        assert seen.isdisjoint(d["parent"])
        seen.update(d["parent"])
        g = groups(d)
        low = ~g["moving"]
        rows.append(initial_features(d)[low])
        starts.append(g["start"][low])
        holds.append(g["hold"][low])
        folds.append(np.full(low.sum(), f))
    with np.load(DIR/"h57_train.npz") as a:
        assert a["split"].item() == digest()
        np.testing.assert_array_equal(sorted(seen), a["drives"])
        np.testing.assert_array_equal(np.vstack(rows), a["x"])
        np.testing.assert_array_equal(np.concatenate(starts), a["y"])
    np.savez(DIR/"h58_fold.npz", fold=np.concatenate(folds), hold=np.concatenate(holds), split=digest())


def platt(logits, labels):
    a = np.column_stack([np.ones(len(logits)), logits])
    beta = np.array([0., 1.])
    for _ in range(20):
        p = sigmoid(a@beta)
        grad = a.T@(p-labels) + .001*beta
        beta -= np.linalg.solve(a.T@(a*(p*(1-p))[:,None])+.001*np.eye(2), grad)
    if not np.isfinite(beta).all() or beta[1] <= 0:
        raise ValueError("Invalid calibration slope")
    return beta


def offset(x):
    # Raise the hurdle after a long stop, relax it for a moving candidate.
    return .5*(x[:,2] >= 1.5) - .5*x[:,11]


def fit(seed):
    assert seed in SEEDS
    with np.load(DIR/"h57_train.npz") as a, np.load(DIR/"h58_fold.npz") as b:
        assert a["split"].item() == b["split"].item() == digest()
        x, y, path = [torch.tensor(a[k], dtype=torch.float32) for k in ("x","y","path")]
        fold, hold = b["fold"], b["hold"]
    logits = np.full(len(y), np.nan)
    for f in range(len(TRAIN)):
        train = fold != f
        net = train_expert(seed, x[train], y[train], path[train])
        with torch.no_grad():
            logits[~train] = net(x[~train])[1].numpy()
    assert np.isfinite(logits).all()
    beta = platt(logits, y.numpy())
    z = beta[0]+beta[1]*logits
    cuts = np.quantile(np.c_[z, z-offset(x.numpy())][hold], .98, axis=0, method="higher")
    hard = hold & (logits >= np.quantile(logits[hold], .90))
    net = train_expert(seed, x, y, path, torch.tensor(1+2*hard, dtype=torch.float32))
    torch.save(dict(seed=seed, split=digest(), state=net.state_dict()), DIR/f"h58_hard_{seed}.pt")
    np.savez(DIR/f"h58_cal_{seed}.npz", split=digest(), seed=seed, beta=beta, cuts=cuts,
             logits=logits, hard=hard)
    print(seed, beta, cuts, hard.sum(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "prepare":
        prepare()
    else:
        fit(int(sys.argv[1]))
