"""Exploratory development sweep of a shared low-speed extent penalty."""
from pathlib import Path
import sys
import torch

from experiments.evaluate_bc import summary
from experiments.evaluate_departures import MODES, REFS, evaluate
from experiments.train_ppo import OUT, SEEDS, verified

GRID = {"penalty_050": .5, "penalty_075": .75, "penalty_100": 1., "penalty_125": 1.25}


def calibrate(path, seed):
    assert seed in SEEDS
    pack = torch.load(OUT / f"roll_hard_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["method"], pack["seed"], pack["digest"]) == ("roll_hard", seed, verified())
    for name, penalty in GRID.items():
        weight = pack["state"]["weight"].clone()
        weight[0] -= penalty
        torch.save(dict(pack, method=name, state={"weight":weight}, penalty=penalty),
                   OUT / f"{name}_{seed}.pt")
    evaluate(path, seed, GRID, "calibration", "ppo_train.npz", "departure", (*REFS, *MODES))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary("calibration", (*REFS, *MODES, *GRID),
                [(m, ref) for m in GRID for ref in ("student", "roll_hard")])
    else:
        calibrate(Path(sys.argv[1]), int(sys.argv[2]))
