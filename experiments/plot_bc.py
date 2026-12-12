"""Render the four-way selector comparison from aggregate development results."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    with Path("results/bc_scores.csv").open() as f:
        scores = {(r["model"], r["subset"], r["metric"]):float(r["value"])
                  for r in csv.DictReader(f) if r["seed"] == "mean"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    fig.subplots_adjust(left=.14, right=.97, top=.80, bottom=.10, wspace=.49, hspace=.56)
    fig.text(.036, .922, "Behavior cloning and PPO", fontsize=19, weight="bold", color="#18324A")
    fig.text(.036, .862, "Pittsburgh development   /   1,652 episodes   /   17 drives   /   three seeds",
             color="#516780")
    for ax, (group, metric, label, unit) in zip(axes.flat, [
            ("start", "reaches_2m", "Starts reaching 2 m  (n=94)", "%"),
            ("hold", "reaches_2m", "Holds reaching 2 m  (n=332)", "%"),
            ("all", "mean_error", "Mean position error", " m"),
            ("all", "overlap", "Vehicle box overlap", "%")]):
        vals = [scores[m, group, metric] * (100 if unit == "%" else 1)
                for m in ("original", "ppo_v3", "bc", "bc_ppo")]
        bars = ax.barh(range(4), vals, color=["#96A7B7", "#465B93", "#078072", "#BE6B28"], height=.6)
        ax.bar_label(bars, labels=[(f"{v:.2f}" if unit == "%" else f"{v:.3f}") + unit
                                   for v in vals], padding=5)
        ax.set_yticks(range(4), ["Original", "PPO V3", "BC", "BC + PPO"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.36 * max(vals))
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(label, loc="left", fontsize=11, color="#18324A", weight="bold")
    fig.text(.036, .025, "Six-second replay with recorded traffic. Overlap is a geometric proxy.",
             color="#516780", fontsize=10)
    fig.savefig("figures/bc.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
