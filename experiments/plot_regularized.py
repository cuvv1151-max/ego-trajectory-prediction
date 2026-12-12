"""Fixed-seed development results. Points are per-seed values."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    with Path("results/reg_scores.csv").open() as f:
        data = {(r["model"], r["seed"], r["subset"], r["metric"]):float(r["value"])
                for r in csv.DictReader(f)}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    fig.subplots_adjust(left=.09, right=.97, top=.77, bottom=.10, wspace=.26, hspace=.64)
    fig.text(.04, .915, "Behavior cloning during PPO fine-tuning", weight="bold",
             fontsize=18, color="#18324A")
    fig.text(.04, .85, "Pittsburgh development   /   1,652 episodes   /   bars show means, dots show seeds 17, 37 and 73",
             color="#435971")
    methods = ["bc", "bc_ppo", "reg01", "reg05", "reg10"]
    for ax, (g, k, title, scale) in zip(axes.flat, [
            ("start", "reaches_2m", "Starts reaching 2 m (%)", 100),
            ("hold", "reaches_2m", "Holds reaching 2 m (%)", 100),
            ("all", "mean_error", "Mean position error (m)", 1),
            ("all", "overlap", "Vehicle box overlap (%)", 100)]):
        def values(seed):
            return [data[m, seed, g, k] * scale for m in methods]
        bars = ax.bar(range(5), values("mean"), width=.72,
                      color=["#93A5B4", "#59689A", "#258780", "#258780", "#258780"])
        vals = [values(seed) for seed in ("17", "37", "73")]
        for offset, row in zip((-.14, 0, .14), vals):
            ax.scatter([x + offset for x in range(5)], row, color="#112B43", s=23,
                       edgecolor="white", linewidth=.65, zorder=3)
        top = max(max(row) for row in vals)
        for i, bar in enumerate(bars):
            ax.text(i, max(row[i] for row in vals)+top*.06, format(bar.get_height(),
                    ".3f" if scale == 1 else ".2f"), ha="center", fontsize=9)
        ax.set_ylim(0, top*1.25)
        ax.set_xticks(range(5), ["BC", "\u03bb=0", "\u03bb=0.1", "\u03bb=0.5", "\u03bb=1"])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", fontsize=11, color="#18324A", weight="bold")
    fig.savefig("figures/regularized.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
