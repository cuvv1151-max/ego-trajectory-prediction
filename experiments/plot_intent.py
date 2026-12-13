"""Row-normalized first-decision confusion matrices averaged over seeds."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    with Path("results/intent_confusion.csv").open() as f:
        data = list(csv.DictReader(f))
    labels = ["hold", "start", "creep", "moving"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    fig.subplots_adjust(left=.13, right=.97, bottom=.19, top=.73, wspace=.43)
    fig.text(.04, .91, "Three-second motion classification", fontsize=18,
             weight="bold", color="#18324A")
    fig.text(.04, .84, "Rows show recorded classes. Columns show predictions. Each row sums to 100% before rounding.",
             fontsize=10, color="#465669")
    for ax, method, title in zip(axes, ["aux", "balanced"],
                                 ["Inverse square-root weights", "Inverse-frequency weights"]):
        rows = [r for r in data if r["model"] == method]
        cm = np.array([[int(r[k]) for k in labels] for r in rows]).reshape(3, 4, 4)
        assert all(r["actual"] == labels[i % 4] for i, r in enumerate(rows))
        counts = cm[0].sum(1)
        pct = (cm / cm.sum(2, keepdims=True)).mean(0) * 100
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i, j in np.ndindex(4, 4):
            ax.text(j, i, f"{pct[i,j]:.1f}%", ha="center", va="center",
                    color="white" if pct[i,j] > 50 else "#18324A")
        ax.set_xticks(range(4), [k.title() for k in labels])
        ax.set_yticks(range(4), [f"{k.title()} ({n})" for k, n in zip(labels, counts)])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11, weight="bold", pad=10)
    fig.text(.04, .046, "Pittsburgh development   /   1,652 episodes   /   one decision per episode   /   mean of three seeds",
             fontsize=10, color="#465669")
    fig.savefig("figures/intent.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
