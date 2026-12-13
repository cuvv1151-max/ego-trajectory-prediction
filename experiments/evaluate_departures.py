"""Paired evaluation of training-only false departure mining."""
import csv
import numpy as np
from experiments.evaluate_loop import align
from experiments.train_ppo import read_replay
from pathlib import Path
import sys

from experiments.evaluate_bc import summary
from experiments.evaluate_mined import evaluate
from experiments.evaluate_multimodal import save
from experiments.train_departures import MODES
from experiments.train_ppo import OUT, SEEDS

REFS = ("student", "hard_hold")


def aggregate():
    from experiments.evaluate_progress import groups
    d = read_replay("train")
    holds = groups(d)["hold"]
    rows, timing, masks = [], [], []
    for seed in SEEDS:
        with (OUT / f"departure_fit_{seed}.csv").open() as f:
            header, *values = csv.reader(f)
        assert [v[1] for v in values] == list(MODES)
        rows.extend(values)
        with np.load(OUT / f"departure_train_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"], d["idx"])
            hard = z["hard"]
            assert not (hard & ~holds).any()
            masks.append(hard[holds])
            t = d["times"][hard, 4:]
            xy = align(z["trace"][hard], t)[:, :, :2]
            reached = np.linalg.norm(xy - xy[:, :1], axis=2) >= 2.
            assert reached.any(1).all() and hard.sum() == int(values[0][5])
            first = t[np.arange(len(t)), reached.argmax(1)]
            timing.append([seed, len(first), (first <= 3).sum(), (first > 3).sum(),
                           np.median(first) if len(first) else ""])
    print("Train hold episodes flagged by 0/1/2/3 seeds", np.bincount(np.sum(masks, axis=0), minlength=4))
    save("departure_timing", "seed errors by_3s after_3s median_seconds", timing)
    save("departure_training", " ".join(header), rows)
    summary("departure", (*REFS, *MODES), [(m, ref) for m in MODES for ref in REFS]
            + [("roll_hard", "roll_equal"), ("roll_hard", "roll_uniform")])


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        aggregate()
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]), MODES, "departure",
                 "ppo_train.npz", "mining", REFS)
