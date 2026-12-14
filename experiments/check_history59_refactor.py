"""Check tagged subset replays against the frozen round 5.9 outputs without overwriting them."""
import argparse
from pathlib import Path

import numpy as np

from experiments.history59_report import DIR, MODES, SEEDS, main as report


def check(tag):
    runs = {}
    for seed in SEEDS:
        for mode in MODES:
            suffix = f"{mode}_{seed}.npz"
            with np.load(DIR / f"h59_{suffix}") as ref, np.load(DIR / f"h59_{tag}_{suffix}") as new:
                if set(ref) != set(new):
                    raise ValueError(f"{suffix}: different fields")
                runs[mode, seed] = dict(new)
                for key, value in runs[mode, seed].items():
                    original = ref[key]
                    if value.dtype != original.dtype or not np.array_equal(value, original):
                        raise ValueError(f"{suffix}: mismatch in {key}")
        print(f"seed {seed}: {len(MODES)} modes matched")

    prefix = "refactor_check"
    report(runs, prefix)
    for name in ("pairs", "routing", "scores"):
        reference = Path("results") / f"history59_{name}.csv"
        generated = Path("artifacts/joint") / f"{prefix}_{name}.csv"
        if generated.read_bytes() != reference.read_bytes():
            raise ValueError(f"{reference}: bytes differ, check values and line endings")
        print(f"{name}: identical CSV")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Tag passed to experiments.history59 --tag")
    check(parser.parse_args().tag)
