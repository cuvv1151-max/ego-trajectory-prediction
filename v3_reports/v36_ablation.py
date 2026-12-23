"""V3.6 development replay with one reranking cost at a time."""
import argparse
from pathlib import Path

import numpy as np

from tools.round9_batch import bind, exclusive
from v3_reports import v34_full as full
from v3_reports.v34_full import CITIES, ROOT, RUNS, SEEDS, inspect_run, r
from v3_reports.v34_rank import rerank

OUT = r.OUT / "v36"
ARMS = ("A1", "A2")


class ZeroMap:
    """Disable only the scoring cost. The planner and H2 retain real maps."""

    @staticmethod
    def outside(xy):
        return np.zeros(xy.shape[:-1], dtype=bool)


def score(draws, area, arm, changes, timestamps):
    if arm == "A1":
        return rerank(draws, area, "M1", changes, timestamps)
    if arm == "A2":
        return rerank(draws, ZeroMap(), "M2", changes, timestamps)
    raise ValueError(arm)


def source_key():
    return r.key_for(full.source_key(), r.digest(Path(__file__)),
                     r.digest(ROOT / "tools/round9_batch.py"))


def verify(city, path, key, arms):
    """Rebuild the exact V3.4d signature for the reused and new runs."""
    r.check_map(path, city)
    d = r.load(city)
    inputs = (city, key, r.digest(path), r.digest(r.signals(city)),
              r.digest(ROOT / f"artifacts/v2/routes_{city}.npz"),
              *[d[k] for k in ("T", "parent", "poses", "times", "offsets", "boxes")])
    for source, folder, names in ((full.source_key(), full.OUT, ("M2",)),
                                  (source_key(), OUT, arms)):
        if not names:
            continue
        data_key = r.key_for(source, *inputs)
        for seed in SEEDS:
            base = RUNS / f"{city}_attention_{seed}.npz"
            with np.load(base) as z:
                weight = str(z["weights"])
            inspect_run(base, d["T"], d["parent"], weight, key)
            for arm in names:
                name = f"{city}_{arm}_{seed}"
                target = folder / f"{name}.npz"
                inspect_run(target, d["T"], d["parent"], weight, key)
                with np.load(target) as z:
                    r.require(str(z["source"]) == source, "Source drift " + name)
                    r.require(str(z["signature"]) == r.key_for(data_key, weight, name),
                              "Input drift " + name)
    print("Verified", city, "baseline, M2", *arms, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    # Bind a private copy so frozen V3.4d files and module globals stay unchanged.
    run = bind(full.run, OUT=OUT, ARMS=ARMS, source_key=source_key, rerank=score)
    with exclusive(OUT / "run.lock"):
        r.require(len(full.status()) == 18, "Incomplete original runs")
        _, key = r.audit()
        for city, path in zip(CITIES, args.maps):
            verify(city, path, key, ())
        with r.ZipFile(r.OUT / "v32_results.zip") as archive:
            for city, path in zip(CITIES, args.maps):
                run(city, path, archive, key)
                verify(city, path, key, ARMS)
        print("Verified all 12 V3.6 runs", flush=True)


if __name__ == "__main__":
    main()
