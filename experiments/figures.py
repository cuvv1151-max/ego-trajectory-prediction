"""Render aggregate comparisons and a synthetic illustration with no raw records."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
colors = ["#8393AA", "#008074", "#CB5425"]
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": "#163047",
        "axes.labelcolor": "#163047",
    }
)


def save(name):
    plt.savefig(
        root / "figures" / (name + ".png"),
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.24,
    )
    plt.close()


def chart(file, fields, labels, series, names, title, output):
    with (root / "results" / file).open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    y = np.arange(len(labels))
    for j, (model, label) in enumerate(zip(series, names)):
        values = [
            float(
                next(
                    r
                    for r in rows
                    if all(r[k] == v for k, v in match.items())
                    and r.get("model", r.get("model_or_seed")) == model
                )["ADE_m" if "ADE_m" in rows[0] else "ADE"]
            )
            for match in fields
        ]
        bars = ax.barh(
            y + (j - (len(series) - 1) / 2) * 0.23,
            values,
            0.19,
            color=colors[j],
            label=label,
        )
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=10)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=9)
    ax.xaxis.grid(True, color="#E9EFF2")
    ax.set_axisbelow(True)
    ax.margins(x=0.14)
    ax.set_title(title, loc="left", weight="bold", pad=36)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.015, 0.98))
    ax.set_xlabel("Average displacement error (m)    /    lower is better")
    save(output)


chart(
    "metrics.csv",
    [dict(data=d, slice="all") for d in ("source_val", "target")],
    ["nuScenes validation", "nuPlan Mini external"],
    ["CV", "mean"],
    ["Constant velocity", "Residual MLP"],
    "Frozen model transfer across datasets",
    "model_comparison",
)
chart(
    "test_scores.csv",
    [dict(group=s, seed="mean") for s in ("hold", "creep", "start")],
    ["Hold   (3,890)", "Creep   (216)", "Start   (271)"],
    ["Motion", "quiet_2_0.05_0.2", "linear"],
    ["Original MLP", "Selected gate", "Linear gate"],
    "Low-speed gating reduces drift but increases start error",
    "failure_cases",
)
fig, ax = plt.subplots(figsize=(9.4, 2.8))
t = np.arange(0, 3.1, 0.5)
ax.plot(np.arange(-4, 1), np.zeros(5), "o-", color="#193553", label="Observed")
ax.plot(t * 2, 0 * t, "o--", color=colors[0], label="Constant velocity")
ax.plot(
    t * 2 - 0.12 * t * t,
    0.29 * t * t,
    "o-",
    color=colors[1],
    label="Adjusted trajectory",
)
ax.axvline(0, color="#B0BEC7", lw=1)
ax.set_aspect("equal")
ax.set_title(
    "Five observed positions and six future steps   /   synthetic illustration",
    loc="left",
    weight="bold",
    pad=32,
)
ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.015, 1))
ax.set_xlabel("Forward (m)")
ax.set_ylabel("Left (m)")
ax.set_ylim(-0.35, 3.1)
save("trajectory_prediction")
