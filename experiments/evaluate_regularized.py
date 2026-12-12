"""Evaluate fixed BC penalties against the two matched BC baselines."""
import csv
from pathlib import Path
import sys

from experiments.evaluate_bc import replay, summary
from experiments.evaluate_multimodal import save
from experiments.train_regularized import HEADER, WEIGHTS, OUT, SEEDS


def aggregate():
    rows = []
    for seed in SEEDS:
        with (OUT / f"reg_training_{seed}.csv").open() as f:
            reader = csv.reader(f)
            assert next(reader) == HEADER.split()
            records = list(reader)
        assert [(int(r[0]), r[1], float(r[2]), int(r[3])) for r in records] == [
            (seed, name, weight, j) for name, weight in WEIGHTS.items() for j in range(1, 7)]
        rows.extend(records)
    save("reg_training", HEADER, rows)
    references = ("bc", "bc_ppo")
    comparisons = [(name, base) for name in WEIGHTS for base in references]
    comparisons += [("reg05", "reg01"), ("reg10", "reg01"), ("reg10", "reg05")]
    summary("reg", (*references, *WEIGHTS), comparisons)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        aggregate()
    else:
        replay(Path(sys.argv[1]), int(sys.argv[2]), regularized=True)
