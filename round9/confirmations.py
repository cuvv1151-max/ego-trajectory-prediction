"""Forest plot of every pre-registered planning confirmation, round 9 included, from the bundled result tables.

    python -m round9.confirmations     # figures/confirmations.png

experiments/plot_rounds.py draws rounds 6a to 8 and is covered by the round 9 lock, so this script extends it from
outside. Needs no data download.
"""
from pathlib import Path

from experiments import plot_rounds as old


def estimates():
    """Three groups of rows (kind, label, estimate, low, high, verdict): those of plot_rounds.py and round 9's two."""
    def new(comparison, metric, kind, scale, label):
        r = old.rows("round9_scores.csv", comparison=comparison, seeds="all_seeds", cohort="all", metric=metric)
        verdict = old.rows("round9_decision.csv", comparison=comparison, criterion="verdict")["passed"].capitalize()
        return kind, label, *(scale*float(r[k]) for k in ("difference", "low", "high")), verdict
    items = [(it[0], it[1].split(" (")[0], *it[2:]) for it in old.estimates()]
    mpc = new("C1", "overlap", "pp", 100, "9 C1 · Las Vegas, 100 drives\nBox overlap, hold-rule MPC")
    diffusion = new("C2", "mean_error", "m", 1, "9 C2 · Las Vegas, 100 drives\nReplay error, diffusion planner")
    return [("Slow-roll starts that reach 2 m, difference in percentage points (higher is better)", ".2f", items[:2]),
            ("Box overlap, difference in percentage points (lower is better)", ".2f", [items[2], mpc]),
            ("Replay mean error, difference in metres (lower is better)", ".3f", [*items[3:], diffusion])]


def main(out=old.ROOT/"figures/confirmations.png"):
    groups = estimates()
    fig, axes = old.plt.subplots(3, 1, figsize=(9.8, 7.4), gridspec_kw=dict(
        hspace=.72, height_ratios=[len(items) for _, _, items in groups]))
    for ax, (unit, digits, items) in zip(axes, groups):
        old.draw(ax, items, unit, lambda v: f"{v:+{digits}}".replace("-", "−"))
        ax.margins(x=.06)
    fig.text(.01, .988, "Pre-registered planning confirmations, rounds 6a to 9", fontsize=13, weight="bold",
             color=old.TEXT, va="top")
    fig.text(.01, .955, "Each row is one primary outcome on drives sealed until its lock. Dots are seed-averaged "
             "differences;\nlines are 95% paired drive-bootstrap intervals. Filled: confirmed.",
             fontsize=9, color=old.MUTED, va="top")
    fig.subplots_adjust(left=.29, right=.62, top=.875, bottom=.07)
    fig.savefig(out, dpi=160, facecolor="white")
    old.plt.close(fig)
    return Path(out)


if __name__ == "__main__":
    print(main())
