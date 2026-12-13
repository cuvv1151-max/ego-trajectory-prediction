"""Render the fixed-seed replay comparison from aggregate CSV data."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/mining_scores.csv") as f:
        rate = {(r["model"], r["subset"], r["seed"]): 100 * float(r["value"])
                for r in csv.DictReader(f) if r["metric"] == "reaches_2m"}
    models = ["student", "light", "mined", "hard_hold"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, group, label, limit in zip(axes, ["start", "hold"],
            ["Recorded starts (94)  /  higher is better", "Recorded holds (332)  /  lower is better"],
            [78, 26]):
        for y, m in enumerate(models):
            avg = rate[m, group, "mean"]
            ax.barh(y, avg, height=.55, color=["#add0ec", "#b9c7cf", "#efbd80", "#62c7b5"][y])
            for s in ("17", "37", "73"):
                ax.scatter(rate[m, group, s], y, s=18, color="#142e45", zorder=3)
            ax.text(limit, y, f"{avg:.1f}%", va="center", ha="right", weight="bold")
        ax.set(xlim=(0, limit), ylim=(3.6, -.6), yticks=range(4),
               yticklabels=["Student", "Signal", "Mined", "Hard hold"])
        ax.set_title(label, fontsize=11, loc="left", pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("Replays reaching 2 m (%)")
    fig.suptitle("Pittsburgh development replay   /   6 seconds", weight="bold", fontsize=14)
    fig.text(.5, .025, "Bars show means across seeds. Dots show individual seeds (17, 37, 73).",
             ha="center", color="#405972")
    fig.tight_layout(rect=(0, .09, 1, .98))
    fig.savefig("figures/mining.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
