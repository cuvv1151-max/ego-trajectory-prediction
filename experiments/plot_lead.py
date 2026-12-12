"""Paired effects on the 32 Pittsburgh test drives."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    with Path("results/ppo_v3_test_paired.csv").open() as f:
        rows = {(r["subset"], r["metric"]): r for r in csv.DictReader(f)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    fig.subplots_adjust(left=.14, right=.96, top=.69, bottom=.23, wspace=.64)
    fig.text(.035, .88, "PPO V3 minus V1   /   six-second replay", fontsize=17,
             weight="bold", color="#18324A")
    fig.text(.035, .79, "Pittsburgh   |   32 held-out drives   |   3,341 episodes   |   three fixed seeds")
    for ax, title, items in [
        (axes[0], "Change in centimetres", [
            ("Mean error", "all", "mean_error"), ("Final error", "all", "final_error"),
            ("Progress", "all", "progress")]),
        (axes[1], "Change in percentage points", [
            ("Start: 2 m", "start", "reaches_2m"), ("Hold: 2 m", "hold", "reaches_2m"),
            ("Off map", "all", "off_map"), ("Overlap", "all", "overlap")])]:
        ax.axvline(0, color="#8495A9", lw=1)
        for i, (_, group, metric) in enumerate(items):
            row = rows[group, metric]
            d, lo, hi = [100 * float(row[k]) for k in ("delta", "low", "high")]
            color = "#006C71" if ax is axes[0] else "#455994"
            ax.errorbar(d, -i, xerr=[[d-lo], [hi-d]], fmt="o", capsize=4, color=color)
        ax.set_yticks([-i for i in range(len(items))], [x[0] for x in items])
        ax.set_ylim(.5-len(items), .5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11, weight="bold")
    fig.text(.035, .055, "Bars show 95% paired drive bootstrap intervals. Start and hold use peak displacement of at least 2 m.",
             color="#465669", fontsize=10)
    fig.savefig("figures/ppo_v3.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
