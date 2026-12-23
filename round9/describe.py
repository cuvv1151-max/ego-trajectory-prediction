"""Round 9 beyond the verdicts (docs/round9.md): each drive's values, and where G's extra replay error arises.
Written after the verdicts. Descriptive: nothing here decides anything.

    python -m round9.describe tables DRIVES SCORES MANIFEST   # results/round9_drives.csv, results/round9_motion.csv
    python -m round9.describe plot                            # figures/round9.png, from those two tables

`tables` reads the saved replays and needs shapely and pyproj, as round9/recheck.py does. `plot` needs no data.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DRIVES, MOTION, FIGURE = "results/round9_drives.csv", "results/round9_motion.csv", "figures/round9.png"
SYSTEMS, METRICS = ("R0", "R1", "G", "P"), ("overlap", "off_map", "mean_error")
SERIES, TEXT, MUTED, GRID = "#257de0", "#191919", "#666666", "#d9d9d9"  # as in experiments/plot_rounds.py


def write(name, head, rows):
    with (ROOT/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows([f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in rows)


def kinds(poses, times):
    """What the logged car did in the six seconds, for clips that start at 0.5 m/s or faster."""
    speed = lambda a, b: np.hypot(*(poses[:, b, :2] - poses[:, a, :2]).T)/(times[:, b] - times[:, a])
    first, last = speed(3, 4), speed(-6, -1)
    yaw = np.unwrap(poses[:, 4:, 2], axis=1)
    moving, turning = first >= .5, abs(np.degrees(yaw[:, -1] - yaw[:, 0])) > 30
    straight, stops = moving & ~turning, last < .5
    return {"steady speed (within 2 m/s)": straight & ~stops & (abs(last - first) <= 2),
            "comes to rest (below 0.5 m/s)": straight & stops,
            "turns by more than 30 degrees": moving & turning,
            "slows by more than 2 m/s": straight & ~stops & (last - first < -2),
            "speeds up by more than 2 m/s": straight & ~stops & (last - first > 2)}


def tables(drives, scores, manifest):
    from round9 import recheck as rc
    parents, values, groups = [], {(s, m): [] for s in SYSTEMS for m in METRICS}, []
    track = {(s, side): [] for s in ("R1", "G") for side in ("along", "across")}
    for k, record in enumerate(json.loads(Path(manifest).read_text(encoding="utf-8"))["drives"]):
        with np.load(Path(drives)/record["parent"]/"replay.npz") as z:
            poses, times = z["poses"], z["times"]
        parents += [record["parent"]]*len(poses)
        groups.append(kinds(poses, times))
        truth, c, s = poses[:, 5:], np.cos(poses[:, 5:, 2]), np.sin(poses[:, 5:, 2])
        for system in SYSTEMS:
            saved = []
            for run in dict.fromkeys(rc.RUNS[system]):
                with np.load(Path(scores)/run/f"{k + 1:03d}_{record['parent']}.npz") as z:
                    saved.append({key: z[key] for key in (*METRICS, "trace")})
            for m in METRICS:
                values[system, m].append(np.mean([x[m] for x in saved], 0))
            if system in ("R1", "G"):
                gap = np.stack([rc.at(x["trace"], times[:, 5:])[:, :, :2] for x in saved]) - truth[None, :, :, :2]
                track[system, "along"].append(abs(gap[..., 0]*c + gap[..., 1]*s).mean((0, 2)))
                track[system, "across"].append(abs(gap[..., 1]*c - gap[..., 0]*s).mean((0, 2)))
    parents = np.array(parents)
    values, track = ({k: np.concatenate(v) for k, v in x.items()} for x in (values, track))
    cells = [(s, m) for m in METRICS for s in SYSTEMS]
    write(DRIVES, ["drive", "clips", *(f"{s}_{m}" for s, m in cells)],
          [[p, int((parents == p).sum()), *(float(values[cell][parents == p].mean()) for cell in cells)]
           for p in dict.fromkeys(parents.tolist())])
    extra = values["G", "mean_error"] - values["R1", "mean_error"]
    masks = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
    masks["at rest or below 0.5 m/s at the start"] = ~np.any(list(masks.values()), 0)
    rows = []
    for name, m in masks.items():
        c = rc.interval(extra[m], parents[m])
        rows.append([name, c["clips"], c["drives"], *(float(values[s, "mean_error"][m].mean()) for s in ("R1", "G")),
                     c["estimate"], c["low"], c["high"], float(extra[m].sum()/extra.sum()),
                     *(float(track[s, side][m].mean()) for side in ("along", "across") for s in ("R1", "G"))])
    write(MOTION, ["logged_motion", "clips", "drives", "R1_mean_error", "G_mean_error", "difference", "low", "high",
                   "share_of_total_difference", "R1_along_track", "G_along_track", "R1_cross_track", "G_cross_track"], rows)


def read(name):
    with (ROOT/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    drives, motion = read(DRIVES), read(MOTION)[:5]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), width_ratios=(1, 1, 1.05), layout="constrained")
    for ax, metric, a, b, unit, scale, low, high, step, title in (
            (axes[0], "overlap", "R0", "R1", "box overlap, % of clips", 100, -.5, 16.5, 4,
             "C1: overlap falls with the MPC in {} of 100 drives"),
            (axes[1], "mean_error", "R1", "G", "mean replay error (m)", 1, .7, 3.7, .5,
             "C2: error rises with diffusion in {} of 100 drives")):
        x, y = (np.array([scale*float(r[f"{s}_{metric}"]) for r in drives]) for s in (a, b))
        assert low < min(x.min(), y.min()) and max(x.max(), y.max()) < high, "a drive lies outside the panel"
        ax.plot([low, high], [low, high], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.scatter(x, y, s=26, color=SERIES, alpha=.65, edgecolor="white", linewidth=.5, zorder=2)
        ax.text(.62, .72, "equal", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
        ticks = np.arange(step*np.ceil(low/step), high, step)
        ax.set(xlim=(low, high), ylim=(low, high), xticks=ticks, yticks=ticks, xlabel=f"{a}: {unit}",
               ylabel=f"{b}: {unit}", aspect="equal")
        better = x > y if metric == "overlap" else y > x
        ax.set_title(title.format(int(better.sum())), loc="left", fontsize=10)
    ax = axes[2]
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    for i, r in enumerate(motion):
        ax.plot([float(r["low"]), float(r["high"])], [i, i], color=SERIES, lw=2, zorder=2)
        ax.scatter(float(r["difference"]), i, s=50, color=SERIES, zorder=3)
    names = [r["logged_motion"].split(" (")[0].replace(" degrees", "°") for r in motion]
    ax.set_yticks(range(len(motion)), [f"{name}\n{int(r['clips']):,} clips" for name, r in zip(names, motion)],
                  color=TEXT, fontsize=9)
    ax.set(ylim=(len(motion) - .5, -.5), xlabel="G minus R1, mean error (m), 95% interval")
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.set_title("G loses most when the logged car keeps its speed", loc="left", fontsize=10)
    return fig


def main(argv):
    if argv[:1] == ["tables"] and len(argv) == 4:
        tables(*argv[1:])
    elif argv == ["plot"]:
        figure().savefig(ROOT/FIGURE, dpi=150, facecolor="white")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
