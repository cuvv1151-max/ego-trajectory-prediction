"""Visualize paired effects on the fixed historical holdout."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    with Path("results/holdout_paired.csv").open() as f:
        data = {(r["subset"], r["metric"]):r for r in csv.DictReader(f)}
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, (group, metric, label) in enumerate([
            ("start", "reaches_2m", "Start crossing"),
            ("hold", "reaches_2m", "False departure"),
            ("all", "overlap", "Vehicle overlap"),
            ("all", "off_map", "Off map")]):
        r = data[group, metric]
        delta, lo, hi = [100 * float(r[k]) for k in ("delta", "low", "high")]
        color = "#09766e" if (delta > 0) == (i == 0) else "#bb521a"
        ax.plot([lo, hi], [i, i], lw=3, color=color, solid_capstyle="round")
        ax.scatter(delta, i, s=65, color=color, zorder=3)
        ax.text(1.38, i, f"{delta:+.2f}  [{lo:.2f}, {hi:.2f}]", va="center", fontsize=10)
        ax.text(-.23, i, label, ha="right", va="center", fontsize=11)
    ax.axvline(0, color="#84909a", linestyle="--", zorder=0)
    ax.set(xlim=(-.25, 2.1), ylim=(3.55, -.55), yticks=[], xticks=[0,.25,.50,.75,1,1.25])
    ax.set_title("Pittsburgh holdout   /   calibrated model minus student", loc="left", weight="bold", pad=16)
    ax.set_xlabel("Percentage points with 95% drive bootstrap intervals")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(pad=1.6)
    fig.savefig("figures/holdout.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
