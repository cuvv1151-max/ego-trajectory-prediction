"""Generate a replay timing chart and a development operating curve."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def rows(name):
    with (Path("results") / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios":[1, 1.25]})
    timing = rows("departure_timing")
    for i, r in enumerate(timing):
        early, late = int(r["by_3s"]), int(r["after_3s"])
        left.barh(i, early, height=.47, color="#14746f", label="By 3 s" if i == 0 else None)
        left.barh(i, late, left=early, height=.47, color="#edaa57", label="After 3 s" if i == 0 else None)
        left.text(early + late + 1, i, r["errors"], va="center", weight="bold")
    left.set(yticks=range(3), yticklabels=["Seed " + r["seed"] for r in timing],
             ylim=(2.65, -.55), xlim=(0, 67), xlabel="False departures among 405 recorded holds")
    left.legend(loc="lower right", ncol=2, frameon=False)
    left.set_title("When did training replay first reach 2 m?", loc="left", fontsize=11, weight="bold")
    scores = {(r["model"], r["subset"]):100 * float(r["value"]) for r in rows("calibration_scores")
              if r["seed"] == "mean" and r["metric"] == "reaches_2m"}
    names = ["roll_hard", "penalty_050", "penalty_075", "penalty_100", "penalty_125"]
    x, y = [[scores[n, g] for n in names] for g in ("hold", "start")]
    cap = scores["student", "hold"]
    right.axvline(cap, color="#526773", linestyle="--", lw=1)
    right.plot(x, y, "o-", color="#14746f", lw=1.5, label="Hard mining + penalty")
    for a, b, label in zip(x, y, ["0", "0.50", "0.75", "1.00", "1.25"]):
        right.annotate(label, (a,b), xytext=(4,5), textcoords="offset points", fontsize=9)
    right.scatter(cap, scores["student", "start"], color="#b34825", marker="D", label="Student", zorder=3)
    right.set(xlabel="False departures on holds (%)", ylabel="Recorded starts reaching 2 m (%)")
    right.set_title("Development replay at each penalty", loc="left", fontsize=11, weight="bold")
    right.margins(x=.16, y=.20)
    right.legend(frameon=False, loc="lower right", fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=1.6)
    fig.savefig("figures/departures.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
