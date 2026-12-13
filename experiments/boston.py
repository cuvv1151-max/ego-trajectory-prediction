"""External Boston replay of the frozen Pittsburgh comparison."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.holdout import LOCK, SEEDS, manifest, replay_pair
from experiments.prepare_boston import ROOT


def data():
    plan = json.loads((ROOT/"plan.json").read_text())
    assert plan["freeze"] == manifest() == json.loads(LOCK.read_text())
    with np.load(ROOT/"replay.npz") as z:
        d = dict(z)
    assert set(plan["drives"]) == set(d["parent"])
    assert np.all(np.diff(d["times"], axis=1)>0) and d["times"].max() <= 6.
    return d


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed = int(sys.argv[2])
    assert seed in SEEDS
    replay_pair(Path(sys.argv[1]), seed, data(), ROOT/"signals.npz", "boston")
