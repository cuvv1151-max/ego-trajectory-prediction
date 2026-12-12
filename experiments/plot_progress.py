"""Plot three-seed development averages from the published CSV."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    with Path("results/ppo_v2_scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["seed"] == "mean"]
    data = {(r["model"], r["subset"], r["metric"]): float(r["value"]) for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6))
    fig.subplots_adjust(left=.13, right=.97, top=.79, bottom=.11, wspace=.44, hspace=.64)
    fig.text(.036, .92, "Progress reward ablation", fontsize=19, weight="bold", color="#18324A")
    fig.text(.036, .86, "Pittsburgh development replay   /   6 seconds   /   mean of three seeds", color="#506476")
    for ax, (group, key, title, unit) in zip(axes.flat, [
        ("all", "progress", "Route progress", " m"),
        ("all", "off_map", "Map departure", "%"),
        ("start", "reaches_2m", "Reached 2 m during a start", "%"),
        ("hold", "reaches_2m", "Reached 2 m during a hold", "%"),
    ]):
        n = next(r["episodes"] for r in rows if r["subset"] == group)
        values = [data[m, group, key] * (100 if unit == "%" else 1)
                  for m in ("ppo", "ppo_v2", "ranked")]
        bars = ax.barh(range(3), values, color=["#637B9C", "#008478", "#CB813B"], height=.56)
        ax.bar_label(bars, labels=[f"{v:.2f}{unit}" for v in values], padding=5)
        ax.set_yticks(range(3), ["PPO V1", "PPO V2", "Supervised"])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values)*1.34)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{title}  (n={n})", loc="left", fontsize=11, color="#18324A", weight="bold")
    fig.savefig("figures/ppo_v2.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
