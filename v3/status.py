"""Read-only progress by default. Export only after all 18 runs pass checks."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"artifacts/v3/replays"
CITIES = ("boston", "singapore")
KEYS = ("mean_error", "final_error", "overlap", "off_map", "reaches_2m",
        "progress", "jerk_rms", "accel_rms", "distance")
JOBS = {(mode, seed) for mode in ("flat","mean","attention") for seed in (17,37,73)}


def inspect_run(path, tokens, parents, weight, manifest):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["T"], tokens)
        np.testing.assert_array_equal(z["parent"], parents)
        if str(z["weights"]) != weight or str(z["inputs"]) != manifest:
            raise ValueError(f"Fingerprint mismatch in {path.name}")
        values = {}
        for key in KEYS:
            v = z[key]
            if v.shape != tokens.shape or not np.isfinite(v).all():
                raise ValueError(f"Invalid {key} in {path.name}")
            if key in ("overlap","off_map","reaches_2m") and not np.isin(v,[0,1]).all():
                raise ValueError(f"Invalid flag in {path.name}")
            values[key] = float(v.mean())
        return values


def status():
    manifest = hashlib.sha256((ROOT/"results/v3_training_inputs.json").read_bytes().replace(
        b"\r\n",b"\n")).hexdigest()
    with (ROOT/"results/v33_open.csv").open(encoding="utf8") as f:
        weights = {(r["mode"],int(r["seed"])):r["weights"] for r in csv.DictReader(f)}
    if set(weights) != JOBS:
        raise ValueError("Incomplete model list")
    rows = []
    for city in CITIES:
        with np.load(ROOT/f"artifacts/v2/samples_{city}.npz") as d:
            tokens, parents = d["T"], d["parent"]
        if len(set(tokens)) != len(tokens) or len(parents) != len(tokens):
            raise ValueError("Invalid clip keys")
        start = len(rows)
        for (mode, seed), weight in weights.items():
            path = RUNS/f"{city}_{mode}_{seed}.npz"
            if path.exists():
                metrics = inspect_run(path,tokens,parents,weight,manifest)
                rows.append(dict(city=city,mode=mode,seed=seed,clips=len(tokens),
                                 drives=len(set(parents)),**metrics))
        print(city, len(rows)-start, "of 9 runs verified")
    print("Verified clips", sum(r["clips"] for r in rows))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--export",action="store_true")
    rows = status()
    if cli.parse_args().export:
        if len(rows) != 18:
            raise SystemExit("Incomplete replays. No CSV written.")
        with (ROOT/"results/v33_closed.csv").open("w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
