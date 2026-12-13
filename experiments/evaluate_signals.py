"""Paired development outcomes and matched initial-red slices."""
import csv
import numpy as np
from experiments.evaluate_bc import summary
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.train_ppo import OUT, SEEDS, read_replay
from experiments.run_signals import MODES


def aggregate():
    d = read_replay("dev")
    masks = groups(d)
    with np.load(OUT / "lights_dev.npz") as z:
        np.testing.assert_array_equal(z["idx"], d["idx"])
        red = z["features"][0, :, 2] > 0
    records, rows = [], []
    for seed in SEEDS:
        with (OUT / f"signal_fit_{seed}.csv").open() as f:
            header, *r = csv.reader(f)
        assert len(r) == 4
        records.extend(r)
        with np.load(OUT / f"signal_metrics_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"], d["idx"])
            for mode in ("student", *MODES):
                active = np.zeros(len(red), bool)
                if mode != "student":
                    with np.load(OUT / f"signal_{mode}_{seed}.npz") as a:
                        np.testing.assert_array_equal(a["idx"], d["idx"])
                        active = a["active"].any(1)
                for group in ("all", "start", "hold", "creep"):
                    for label, sub in (("all", np.ones_like(red)), ("red", red), ("other", ~red)):
                        g = sub & masks[group]
                        if g.any():
                            rows.append([seed, mode, group, label, g.sum(), active[g].sum(),
                                         z[mode + "/reaches_2m"][g].sum(),
                                         z[mode + "/mean_error"][g].mean()])
    save("signal_training", " ".join(header), records)
    save("signal_slices", "seed model subset initial_status episodes ever_active crossings mean_error", rows)
    summary("signal", ("student", *MODES), (("distance", "student"), ("light", "student"),
                                          ("light", "distance")))


if __name__ == "__main__":
    aggregate()
