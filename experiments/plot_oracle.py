"""Visualize the two distinct comparisons from aggregate CSVs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    with Path("results/oracle_scores.csv").open() as f:
        data = {(r["model"], r["subset"], r["metric"]): float(r["value"])
                for r in csv.DictReader(f) if r["seed"] == "mean"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(left=.055, right=.985, bottom=.24, top=.68, wspace=.24)
    fig.text(.045, .891, "Where are starts lost?", weight="bold", fontsize=18, color="#18324A")
    fig.text(.045, .806, "Pittsburgh development   /   94 starts and 332 holds   /   mean of three seeds")
    colors = ["#687F96", "#107772", "#C4782F"]
    for ax, title, labels, values, scale, limit in [
        (axes[0], "3 s candidate ADE at the start anchor (m)",
         ["Generator top 1", "PPO V3", "Best of four"],
         [data["audit", "start", "anchor_" + k + "_ade"] for k in ("prior", "v3", "min")],
         1, 1.45),
        (axes[1], "6 s replay reaching 2 m (%)",
         ["V3 start", "Oracle start", "V3 hold", "Oracle hold"],
         [data[m, g, "reaches_2m"] for g in ("start", "hold") for m in ("v3", "oracle")],
         100, 116)]:
        bars = ax.bar(labels, [v * scale for v in values], width=.61,
                      color=colors if scale == 1 else colors[1:] * 2)
        ax.bar_label(bars, fmt="%.3f" if scale == 1 else "%.2f", padding=4)
        ax.set_ylim(0, limit)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=7, labelsize=9)
        ax.set_title(title, fontsize=11, weight="bold", pad=11)
    fig.text(.045, .055, "Orange uses logged future positions. The oracle replans every 0.5 s and cannot run online.",
             color="#455B70")
    fig.savefig("figures/oracle.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
