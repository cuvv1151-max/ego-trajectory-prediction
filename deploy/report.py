"""The written rules of deploy/plan.md applied to the measurements.

    python -m deploy.report     # results/deploy_replay.csv, results/deploy_decision.json, figures/deploy_latency.png
"""
import csv
import json

import numpy as np

from deploy.check import CITIES, IMPLEMENTATIONS, RESULTS, THREADS, machine, write
from deploy.graph import REPO, SEEDS

GAP, SAME = .001, .999            # E1: metres between any two plan points, and the share of scenes with the same choice
ERROR, RATE = .005, .001          # E2: metres of two-city mean error, and share of clips with an overlap or off the map
FASTER, AT = .5, 2                # E3: C++ median over PyTorch's in every round, at this many threads


def read(name):
    with (RESULTS/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def same_plans(rows):
    """E1 from deploy_parity.csv."""
    cpp = [r for r in rows if r["implementation"] == "cpp"]
    gap, scenes = max(float(r["max_gap_m"]) for r in cpp), sum(int(r["scenes"]) for r in cpp)
    share = 1 - sum(int(r["other_choice"]) for r in cpp)/scenes
    complete = sorted({(int(r["seed"]), r["city"]) for r in cpp}) == sorted((s, c) for s in SEEDS for c in CITIES)
    return dict(scenes=scenes, max_gap_m=gap, same_choice=share, limits=[GAP, SAME],
                passed=bool(complete and gap <= GAP and share >= SAME))


def replayed():
    """Per city, seed and metric, the stored PyTorch replay, the C++ replay and their difference."""
    from deploy.replay import output
    from experiments import v2_p5
    from experiments.round7_mpc import METRICS
    rows = []
    for city in CITIES:
        for seed in SEEDS:
            with np.load(v2_p5.output(city, seed)) as a, np.load(output(city, seed)) as b:
                np.testing.assert_array_equal(a["T"], b["T"])
                old, new = ({k: z[k].astype(float) for k in METRICS} for z in (a, b))
            agree = v2_p5.agreement(new, old)
            for metric in METRICS:
                rows.append(dict(city=city, seed=seed, metric=metric, clips=agree["clips"],
                                 torch=f"{old[metric].mean():.7f}", cpp=f"{new[metric].mean():.7f}",
                                 difference=f"{(new[metric] - old[metric]).mean():.3e}",
                                 clips_that_differ=int((np.abs(new[metric] - old[metric]) > 1e-4).sum()),
                                 all_metrics_within_1e4=f"{agree['within_1e4']:.6f}"))
    return rows


def same_replays(rows):
    """E2 from deploy_replay.csv. Differences are averaged over seeds, and the error over the two cities as well."""
    mean = lambda city, metric: float(np.mean([float(r["difference"]) for r in rows
                                               if r["city"] == city and r["metric"] == metric]))
    error = float(np.mean([mean(c, "mean_error") for c in CITIES]))
    rates = {f"{c}_{m}": mean(c, m) for c in CITIES for m in ("overlap", "off_map")}
    return dict(two_city_error_difference_m=error, rate_differences=rates, limits=[ERROR, RATE],
                passed=bool(abs(error) <= ERROR and all(abs(v) <= RATE for v in rates.values())))


def faster(rows):
    """E3 from deploy_latency.csv."""
    median = {(r["implementation"], int(r["threads"]), r["round"]): float(r["p50_ms"]) for r in rows}
    ratios = [median["cpp", AT, r]/median["torch", AT, r] for r in sorted({r["round"] for r in rows})]
    return dict(threads=AT, ratios=[round(v, 4) for v in ratios], limit=FASTER, passed=bool(max(ratios) <= FASTER))


def plot(rows, path):
    """Median planning time over the rounds, with the range of the round medians, per thread count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = dict(torch="PyTorch", direct="ONNX, exported as is", single="ONNX, rewritten graph",
                 cpp="C++, rewritten graph")
    fig, axes = plt.subplots(1, len(THREADS), figsize=(9.6, 2.9), sharex=True, sharey=True, layout="constrained")
    for ax, threads in zip(axes, THREADS):
        for y, name in enumerate(IMPLEMENTATIONS[::-1]):
            v = [float(r["p50_ms"]) for r in rows if r["implementation"] == name and int(r["threads"]) == threads]
            ax.barh(y, np.median(v), .62, color="#257de0" if name == "cpp" else "#b9b9b9")
            ax.plot([min(v), max(v)], [y, y], color="#191919", lw=1.2)
            ax.annotate(f"{np.median(v):.1f}", (max(v), y), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=9)
        ax.set_title(f"{threads} thread{'s'*(threads > 1)}", loc="left", fontsize=10)
        ax.set_yticks(range(len(names)), [names[n] for n in IMPLEMENTATIONS[::-1]], fontsize=9)
        ax.tick_params(length=0, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=.16)
    fig.supxlabel("Median time from one scene to one plan (ms); lines span the medians of the rounds", fontsize=9)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    rows = replayed()
    write(RESULTS/"deploy_replay.csv", rows)
    latency = read("deploy_latency.csv")
    record = dict(E1_same_plans=same_plans(read("deploy_parity.csv")), E2_same_replays=same_replays(rows),
                  E3_faster=faster(latency), machine=machine())
    (RESULTS/"deploy_decision.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    plot(latency, REPO/"figures/deploy_latency.png")
    print(json.dumps(record, indent=2))
    for name, rule in record.items():
        if name != "machine":
            print(name, "holds" if rule["passed"] else "does NOT hold")


if __name__ == "__main__":
    main()
