"""The data sets v2 development may read, and their side files (docs/v2_dev.md).

Sets are the Boston and Singapore development sets, named by city, the Boston training parts
train0 to train3 and, from P2, the Pittsburgh training parts pit0 to pit3
(experiments/v2_pittsburgh.py). No test or holdout set is reachable from here.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.multicity_split import ROOT, TRAIN, load as load_part
from experiments.round65_calibrate import data
from experiments.round65_signal import signals as development_signals
from src.features.hdmap import map_zone

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO/"artifacts"/"v2"
DEVELOPMENT = ("boston", "singapore")
PITTSBURGH = tuple(f"pit{i}" for i in range(4))
SETS = DEVELOPMENT + TRAIN + PITTSBURGH
ZONES = {"boston": 19, "singapore": 48, "pittsburgh": 17}  # UTM zone of each city's map


def check(name):
    if name not in SETS:
        raise SystemExit(f"Unknown set {name!r}; v2 development may read {', '.join(SETS)}")


def city(name):
    check(name)
    return "singapore" if name == "singapore" else "pittsburgh" if name in PITTSBURGH else "boston"


def check_map(map_path, place):
    """Refuse a map of another city, read from its projected coordinate system."""
    with closing(sqlite3.connect(Path(map_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if map_zone(db) != ZONES[place]:
            raise SystemExit(f"{map_path} is not the {place} map")


def load(name):
    check(name)
    if name in DEVELOPMENT:
        return data(name)
    if name in PITTSBURGH:
        from experiments.v2_pittsburgh import load as load_pittsburgh
        return load_pittsburgh(name)
    return load_part(name)


def signals(name):
    check(name)
    if name in DEVELOPMENT:
        return development_signals(name)
    if name in PITTSBURGH:
        return FOLDER/"pittsburgh"/name/"signals.npz"
    return ROOT/name/"signals.npz"


def routes_path(name):
    check(name)
    return FOLDER/f"routes_{name}.npz"


def read_routes(name, d):
    """One tuple of roadblock ids per clip, in the clip order of d."""
    with np.load(routes_path(name)) as z:
        np.testing.assert_array_equal(z["T"], d["T"])
        flat, offsets = z["roadblocks"], z["offsets"]
    return [tuple(flat[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:])]
