"""Plot development results of trajectory distillation."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    with Path("results/hybrid_scores.csv").open() as f:
        scores = {(r["model"], r["subset"], r["metric"]):float(r["value"])
                  for r in csv.DictReader(f) if r["seed"] == "mean"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    fig.subplots_adjust(left=.16, right=.97, top=.79, bottom=.13, wspace=.58, hspace=.59)
    fig.text(.04, .914, "Distilling three policies into one", fontsize=18,
             weight="bold", color="#18324A")
    fig.text(.04, .852, "Pittsburgh development   /   17 drives   /   six-second closed-loop replay",
             color="#516780")
    for ax, (group, metric, label, unit) in zip(axes.flat, [
            ("hold", "reaches_2m", "Holds reaching 2 m  (n=332)", "%"),
            ("start", "reaches_2m", "Starts reaching 2 m  (n=94)", "%"),
            ("all", "mean_error", "Mean position error  (n=1,652)", " m"),
            ("all", "final_error", "Final position error  (n=1,652)", " m")]):
        vals = [scores[m, group, metric] * (100 if unit == "%" else 1)
                for m in ("reg05", "medoid", "student", "hybrid")]
        bars = ax.barh(range(4), vals, color=["#8498A9", "#485E94", "#00796C", "#B46831"], height=.59)
        ax.bar_label(bars, labels=[(f"{v:.2f}" if unit == "%" else f"{v:.3f}") + unit
                                   for v in vals], padding=5)
        ax.set_yticks(range(4), ["Baseline", "Teacher", "Student", "Hybrid"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.4 * max(vals))
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(label, loc="left", fontsize=11, color="#18324A", weight="bold")
    fig.text(.04, .043, "Hybrid selects one candidate below 0.5 m/s. Other student decisions use a weighted average.",
             color="#516780", fontsize=10)
    fig.savefig("figures/distill.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
