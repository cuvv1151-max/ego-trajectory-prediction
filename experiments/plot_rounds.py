"""Forest plot of every pre-registered confirmation, read from the bundled result tables.

    python -m experiments.plot_rounds

Needs no data download. Writes figures/rounds.png.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERIES, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#d9d9d9"


def rows(name, **match):
    with (ROOT/"results"/name).open(encoding="utf-8") as f:
        found = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in match.items())]
    assert len(found) == 1, (name, match, len(found))
    return found[0]


def estimates():
    """(panel, label, estimate, low, high, verdict) for each confirmatory primary outcome."""
    a = rows("round6_pairs.csv", subset="rolling", metric="reaches_2m", system="switch", ref="hard")
    b = rows("singapore_pairs.csv", subset="rolling", metric="reaches_2m", system="switch", ref="hard")
    c = rows("round65_confirm_scores.csv", seeds="all_seeds", cohort="all", metric="mean_error")
    d = rows("round7_confirm_scores.csv", comparison="C2", seeds="all_seeds", cohort="all", metric="mean_error")
    e = rows("round8_confirm_scores.csv", comparison="C1", seeds="all_seeds", cohort="all", metric="overlap")
    f = rows("round8_confirm_scores.csv", comparison="C3", seeds="all_seeds", cohort="all", metric="mean_error")
    pp = lambda r, k="difference": 100*float(r[k])
    return [
        ("pp", "6a · Boston test, 50 drives\nSlow-roll starts reaching 2 m (higher is better)",
         pp(a, "delta"), pp(a, "lo"), pp(a, "hi"), "Confirmed"),
        ("pp", "6b · Singapore, 50 drives\nSlow-roll starts reaching 2 m (higher is better)",
         pp(b, "delta"), pp(b, "lo"), pp(b, "hi"), "Confirmed"),
        ("pp", "8 C1 · Singapore, last 70 drives\nBox overlap, hold-rule MPC (lower is better)",
         pp(e), pp(e, "low"), pp(e, "high"), "Confirmed"),
        ("m", "6.5 · Singapore, 50 drives\nReplay error, per-seed calibration",
         float(c["difference"]), float(c["low"]), float(c["high"]), "Confirmed"),
        ("m", "7 C2 · Singapore, 70 drives\nReplay error, PPO plan residual",
         float(d["difference"]), float(d["low"]), float(d["high"]), "Not confirmed"),
        ("m", "8 C3 · Singapore, last 70 drives\nReplay error, calibrated switch vs student",
         float(f["difference"]), float(f["low"]), float(f["high"]), "Rejected: overlap guardrail"),
    ]


def draw(ax, items, unit, fmt):
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    for i, (_, label, est, lo, hi, verdict) in enumerate(items):
        confirmed = verdict == "Confirmed"
        ax.plot([lo, hi], [i, i], color=SERIES, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([est], [i], s=70, zorder=3, color=SERIES if confirmed else "white", edgecolor=SERIES, linewidth=2)
        ax.annotate(f"{fmt(est)} ({fmt(lo)} to {fmt(hi)})  ·  {verdict}", (1.01, i), xycoords=("axes fraction", "data"),
                    va="center", fontsize=9, color=TEXT if confirmed else MUTED)
    ax.set_yticks(range(len(items)), [it[1] for it in items], fontsize=9, color=TEXT)
    ax.set_ylim(len(items)-.4, -.6)
    ax.set_xlabel(unit, fontsize=9, color=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def main(out=ROOT/"figures"/"rounds.png"):
    items = estimates()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), gridspec_kw=dict(hspace=.55))
    draw(axes[0], [it for it in items if it[0] == "pp"], "Difference in percentage points", lambda v: f"{v:+.2f}")
    draw(axes[1], [it for it in items if it[0] == "m"], "Difference in replay mean error, metres (lower is better)", lambda v: f"{v:+.3f}")
    fig.text(.01, .985, "Pre-registered confirmations, rounds 6a to 8", fontsize=13, weight="bold", color=TEXT, va="top")
    fig.text(.01, .945, "Each row is one primary outcome on drives sealed until its lock. Dots are seed-averaged "
             "differences; lines are 95% paired drive-bootstrap intervals. Filled: confirmed.",
             fontsize=9, color=MUTED, va="top")
    fig.subplots_adjust(left=.25, right=.66, top=.85, bottom=.09)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main(*sys.argv[1:]))
