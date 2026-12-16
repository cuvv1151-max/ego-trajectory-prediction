"""The data sets v2 development may read, and their side files (docs/v2_dev.md).

Sets are the Boston and Singapore development sets, named by city, and the Boston training
parts train0 to train3. No test or holdout set is reachable from here.
"""
from pathlib import Path

import numpy as np

from experiments.multicity_split import ROOT, TRAIN, load as load_part
from experiments.round65_calibrate import data
from experiments.round65_signal import signals as development_signals

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO/"artifacts"/"v2"
DEVELOPMENT = ("boston", "singapore")
SETS = DEVELOPMENT + TRAIN


def check(name):
    if name not in SETS:
        raise SystemExit(f"Unknown set {name!r}; v2 development may read {', '.join(SETS)}")


def city(name):
    check(name)
    return "singapore" if name == "singapore" else "boston"


def load(name):
    check(name)
    return data(name) if name in DEVELOPMENT else load_part(name)


def signals(name):
    check(name)
    return development_signals(name) if name in DEVELOPMENT else ROOT/name/"signals.npz"


def routes_path(name):
    check(name)
    return FOLDER/f"routes_{name}.npz"


def read_routes(name, d):
    """One tuple of roadblock ids per clip, in the clip order of d."""
    with np.load(routes_path(name)) as z:
        np.testing.assert_array_equal(z["T"], d["T"])
        flat, offsets = z["roadblocks"], z["offsets"]
    return [tuple(flat[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:])]
