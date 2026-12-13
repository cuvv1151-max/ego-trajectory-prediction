"""Development timing audit. Missed starts count as timing failures."""
import numpy as np
from experiments.evaluate_dagger import METHODS
from experiments.evaluate_loop import align
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.train_ppo import OUT, SEEDS, read_replay


def first_crossing(xy, times):
    radius = np.linalg.norm(xy - xy[:, :1], axis=-1)
    return np.where(radius >= 2, times, np.inf).min(1)


def main():
    d = read_replay("dev")
    times = d["times"][:, 4:]
    truth = d["poses"][:, 4:, :2]
    masks = groups(d)
    start, hold = masks["start"], masks["hold"]
    ref = first_crossing(truth[start], times[start])
    rows, drift = [], []
    for name in METHODS:
        results = []
        for seed in SEEDS:
            source = "ensemble_medoid" if name == "medoid" else f"{name}_dev_{seed}"
            with np.load(OUT / f"{source}.npz") as z:
                np.testing.assert_array_equal(z["idx"], d["idx"])
                xy = align(z["trace"], times)[:, :, :2]
            t = first_crossing(xy, times)
            late = hold & (t > 3.) & np.isfinite(t)
            xy3 = xy[:, :31]
            peak3 = np.linalg.norm(xy3 - xy3[:, :1], axis=2).max(1)
            drift.append([name, seed if name != "medoid" else "fixed", late.sum(),
                          (late & (peak3 > .5)).sum(), (late & (peak3 > 1.)).sum()])
            err = np.linalg.norm(xy - truth, axis=-1)
            results.append([*(err[:, j].mean() for j in (10, 30, 60)),
                            np.mean(np.abs(t[start] - ref) <= 1.),
                            np.mean(t[start] < ref - 1.),
                            np.mean((t[start] > ref + 1.) & np.isfinite(t[start])),
                            np.mean(~np.isfinite(t[start])),
                            np.mean(t[hold] <= 3.),
                            np.mean((t[hold] > 3.) & np.isfinite(t[hold]))])
            np.testing.assert_allclose(sum(results[-1][3:7]), 1.)
            if name == "medoid":
                break
            rows.append([name, seed, *results[-1]])
        rows.append([name, "mean", *np.mean(results, axis=0)])
    save("dagger_drift", "model seed late_hold_crossings beyond_half_m_by_3s beyond_one_m_by_3s", drift)
    save("dagger_timing", "model seed err_1s err_3s err_6s start_within_1s start_early "
         "start_late start_missed hold_by_3s hold_after_3s", rows)


if __name__ == "__main__":
    main()
