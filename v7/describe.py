"""V7 beyond the verdicts (v7/report.md): each drive's values, and the figure drawn from the result tables.
Written after the verdicts. Nothing here decides anything.

    python -m v7.describe tables [RUNS]   # results/v7_drives.csv from the saved replays
    python -m v7.describe plot            # figures/v7_reacting.png from the tables in results/, needs no data
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DRIVES, FIGURE = "results/v7_drives.csv", "figures/v7_reacting.png"
SEEDS, HARD = (17, 37, 73), 4.  # m/s², the limit named in the plan
MODES = dict(recorded=("R0", "R1", "G", "P"), reacting=("R0", "R1", "G", "P"), careless=("R0", "R1", "P"),
             slow=("R0", "R1", "P"))
VALUES = dict(overlap=lambda z: z["side"] > 0, contact_ahead=lambda z: z["side"] == 1,
              contact_other=lambda z: z["side"] == 2, hard_braking=lambda z: z["braking"] > HARD,
              overlap_or_hard_braking=lambda z: (z["side"] > 0) | (z["braking"] > HARD))
INK, MUTED, GRID, AHEAD, OTHER = "#191919", "#5e5e5e", "#e6e6e6", "#1f5fae", "#b7cdea"


def tables(runs):
    """One row per kind of traffic, system and drive: shares of its clips, averaged over the seeds."""
    rows = []
    for mode, systems in MODES.items():
        for system in systems:
            folders = [Path(runs)/mode/(system if system == "P" else f"{system}_{s}") for s in SEEDS]
            for file in sorted(folders[0].glob("*.npz")):
                seeds = []
                for folder in dict.fromkeys(folders):
                    with np.load(folder/file.name) as z:
                        seeds.append({k: float(f(z).mean()) for k, f in VALUES.items()})
                        drive, clips = str(z["parent"][0]), len(z["T"])
                rows.append([mode, system, drive, clips, *(f"{np.mean([s[k] for s in seeds]):.6f}" for k in VALUES)])
    with (ROOT/DRIVES).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "system", "drive", "clips", *VALUES])
        w.writerows(rows)


def read(name=DRIVES):
    with (ROOT/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Drives:
    """Means over clips and their 95% intervals, resampling whole drives as in the plan."""

    def __init__(self, rows=None):
        rows, self.values = read() if rows is None else rows, {}
        names = sorted({r["drive"] for r in rows})
        at = {n: k for k, n in enumerate(names)}
        self.clips = np.zeros(len(names))
        for r in rows:
            self.clips[at[r["drive"]]] = int(r["clips"])
            for k in VALUES:
                self.values.setdefault((r["mode"], r["system"], k), np.zeros(len(names)))[at[r["drive"]]] = float(r[k])
        self.draws = np.random.default_rng(20261212).integers(len(names), size=(5000, len(names)))

    def interval(self, *terms):
        """(estimate, low, high) of a weighted sum of terms (weight, mode, system, metric)."""
        total = self.clips*sum(w*self.values[m, s, k] for w, m, s, k in terms)
        boot = total[self.draws].sum(1)/self.clips[self.draws].sum(1)
        return total.sum()/self.clips.sum(), *np.quantile(boot, (.025, .975))

    def minus(self, mode, b, a, metric="overlap"):
        return self.interval((1, mode, b, metric), (-1, mode, a, metric))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.titlelocation": "left", "axes.titlesize": 11,
                         "axes.axisbelow": True, "hatch.linewidth": .6})
    data = Drives()
    fig, (level, change) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained", width_ratios=(1.18, 1))
    names = dict(R0="R0  pursuit tracker", R1="R1  hold-rule MPC", G="G  diffusion planner, MPC", P="P  PDM-Closed, rules")
    ticks, labels = [], []
    for block, (mode, head) in enumerate((("recorded", "Other vehicles replay their recordings"),
                                          ("reacting", "Other vehicles brake for what blocks them"))):
        level.text(0, 5.3*block - .78, head, fontsize=10, fontweight="bold", va="center")
        for k, system in enumerate(names):
            y = 5.3*block + k
            ahead, other = (100*data.interval((1, mode, system, m))[0] for m in ("contact_ahead", "contact_other"))
            total, low, high = (100*v for v in data.interval((1, mode, system, "overlap")))
            level.barh(y, ahead, .66, color=AHEAD, label="with a vehicle ahead" if not ticks else None)
            level.barh(y, other, .66, left=ahead, color=OTHER, hatch="////", edgecolor="white", lw=0,
                       label="beside or behind" if not ticks else None)
            level.plot([low, high], [y, y], color=INK, lw=1.2, label="95% interval" if not ticks else None)
            level.text(high + .14, y, f"{total:.2f}", va="center")
            ticks.append(y)
            labels.append(names[system])
    level.set(title="Contacts beside and behind mostly go away", yticks=ticks, yticklabels=labels, ylim=(8.75, -1.3),
              xlim=(0, 8.9), xticks=range(0, 9, 2), xlabel="Clips with an overlap (%)")
    handles, texts = level.get_legend_handles_labels()
    keys = sorted(zip(texts, handles), key=lambda k: ("with", "besi", "95% ").index(k[0][:4]))
    level.legend([h for _, h in keys], [k for k, _ in keys], loc="lower right", frameon=False, fontsize=9,
                 title="First contact", title_fontsize=9, alignment="left", handlelength=1.6)

    drivers = dict(recorded="recorded", reacting="reacting", careless="reacting, careless", slow="reacting, 1 s later")
    ticks, labels = [], []
    for block, (b, a, head) in enumerate((("R1", "R0", "MPC minus pursuit tracker (R1 − R0)"),
                                          ("P", "R1", "PDM-Closed minus R1 (P − R1)"))):
        change.text(-4.2, 5.3*block - .78, head, fontsize=10, fontweight="bold", va="center")
        for k, (mode, label) in enumerate(drivers.items()):
            y, (value, low, high) = 5.3*block + k, (100*v for v in data.minus(mode, b, a))
            tested = mode == "reacting" or (mode, b) == ("recorded", "P")
            change.plot([low, high], [y, y], color=AHEAD, lw=2.2 if tested else 1.4, solid_capstyle="butt")
            change.plot(value, y, "o", ms=8, color=AHEAD, mfc=AHEAD if tested else "white", mew=1.6,
                        label={(0, 0): "described only", (0, 1): "tested, limits set beforehand"}.get((block, k)))
            left = -.8 < high < 0  # the number would sit on the zero line
            change.text(low - .16 if left else high + .16, y, f"{value:+.2f}".replace("-", "−"), va="center",
                        ha="right" if left else "left")
            ticks.append(y)
            labels.append(label)
    change.axvline(0, color=MUTED, lw=1, zorder=0)
    change.set(title="The MPC stays ahead, PDM-Closed does not", yticks=ticks, yticklabels=labels,
               ylim=(8.75, -1.3), xlim=(-4.2, 2.3), xticks=range(-4, 3), xlabel="Difference in percentage points, 95% interval")
    handles, texts = change.get_legend_handles_labels()
    change.legend(handles[::-1], texts[::-1], loc="lower left", frameon=False, fontsize=9, bbox_to_anchor=(-.01, .08))
    for ax in (level, change):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=.8)
    return fig


def main(argv):
    if argv[:1] == ["tables"] and len(argv) <= 2:
        tables(argv[1] if argv[1:] else ROOT/"artifacts/v7/runs")
    elif argv == ["plot"]:
        figure().savefig(ROOT/FIGURE, dpi=160, facecolor="white")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
