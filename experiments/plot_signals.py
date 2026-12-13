"""Report initial signal availability and same-approach follow-up."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt


def dev(name):
    with Path("results/signal_" + name + ".csv").open() as f:
        return {r["subset"]:r for r in csv.DictReader(f) if r["split"] == "dev"}


def main():
    a = dev("coverage")["all"]
    b = dev("followup")["start"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    fig.subplots_adjust(left=.18, right=.97, top=.72, bottom=.2, wspace=.99)
    fig.text(.04, .89, "Which signals can the student use?", weight="bold", fontsize=18, color="#18324A")
    fig.text(.04, .815, "Pittsburgh development   /   17 drives   /   1,652 replay episodes", color="#465669")
    for ax, title, labels, values, colors in [
        (axes[0], "Initial frame", ["Any light record", "Mapped approach", "Agreed color", "Low speed + color"],
         [int(a["any_status"]), int(a["approach"]), int(a["red"])+int(a["green"]),
          sum(int(r[c]) for k,r in dev("coverage").items() if k in ("start", "hold", "creep")
              for c in ("red", "green"))], ["#8496AA", "#697E99", "#475D94", "#00786A"]),
        (axes[1], "30 starts initially red", ["Later green", "Red at every tick", "Gaps, no green"],
         [int(b[c]) for c in ("later_green", "always_red", "incomplete_no_green")],
         ["#00786A", "#BA5540", "#8496AA"])]:
        bars = ax.barh(labels, values, color=colors, height=.55)
        ax.bar_label(bars, padding=5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values)*1.23)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.text(.04, .065, "Follow-up checks the initial approach through 5.5 s. A gap can be missing or conflicting data.",
             fontsize=10, color="#465669")
    fig.savefig("figures/signals.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
