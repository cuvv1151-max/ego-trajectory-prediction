"""Drive-paired diagnostics for the residual time envelope."""
import sys
import numpy as np

from experiments.bottleneck import labels, paired, save
from experiments.history5 import DIR, METRICS, SEEDS, digest, load, read
from src.models.history5 import ENVELOPES


def main(seeds=SEEDS, prefix="history54", modes=ENVELOPES):
    d = load("dev")
    groups = labels(d, read(["dev"]))
    metrics = ("ade", "first_step", "first_error", *METRICS)
    runs = {}
    split = digest()
    for seed in seeds:
        for mode in modes:
            with np.load(DIR/f"h54_{mode}_{seed}.npz") as a:
                assert (a["seed"].item(), a["kind"].item(), a["split"].item()) == (seed, mode, split)
                np.testing.assert_array_equal(a["T"], d["T"])
                for k in metrics:
                    v = a[k].astype(float)
                    assert v.shape == (len(d["T"]),) and np.isfinite(v).all()
                    runs.setdefault((mode, k), []).append(v)
    scores, contrasts = [], []
    for subset in ("all", "start", "hold", "slowing", "turn", "multi", "stop"):
        mask = groups[subset]
        for k in metrics:
            if k == "reaches_2m" and subset not in ("start", "hold"):
                continue
            for mode in modes:
                values = np.stack(runs[mode, k])[:, mask]
                avg = values.mean(0)
                for seed, row in zip((*seeds, "mean"), [*values, avg]):
                    scores.append([subset, k, mode, seed, len(row), row.mean()])
                if mode == "quadratic":
                    baseline = avg
                else:
                    stats = paired(avg - baseline, d["parent"][mask])
                    contrasts.append([subset, k, mode, "quadratic", *stats])
    save(prefix + "_scores", "subset metric mode seed n value", scores)
    save(prefix + "_pairs", "subset metric mode ref delta lo hi negative_drives", contrasts)


if __name__ == "__main__":
    if "--matched" in sys.argv:
        main((17, 73), "history54_matched")
        main(SEEDS, "history54_linear", ("quadratic", "linear"))
    else:
        main()
