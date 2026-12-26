"""One Las Vegas test clip driven twice by the same system, R1: the other vehicles replay their recordings, or brake
for what blocks them. The clip was picked by hand after the round was decided, as an illustration
(docs/replay_demo.md).

    python -m v7.animate DRIVES RUNS MAP [OUT]     # figures/reacting.gif

DRIVES and RUNS as for v7/recheck.py, MAP as for round9/recheck.py. Needs shapely and pyproj, like those programs.
"""
import io
import sys
from pathlib import Path

import numpy as np

DRIVE, TOKEN, SYSTEM = "2021.07.21.00.49.45_veh-37", "61b5c1853dbe5674", "R1_17"
VIEW = (-28, 30, -8.1, 8.1)  # metres ahead of and beside the start
ROWS = (("recorded", "Other vehicles replay their recordings", "driven into from behind"),
        ("reacting", "Other vehicles brake for what blocks them", "the vehicles behind slow down"))
TEXT, MUTED, ROAD, CAR, GLASS, HIT, EGO, HELD = ("#191919", "#666666", "#e6e6e6", "#9a9a9a", "#4d4d4d", "#c0261c",
                                                 "#257de0", "#d97a1a")


def load(drives, runs, drive=DRIVE, token=TOKEN, system=SYSTEM):
    """Per kind of traffic: the ego box and the boxes of the other vehicles at each frame, as v7/recheck.py scores
    them, and the vehicles that the ego vehicle holds up."""
    from v7 import recheck as rc
    with np.load(Path(drives)/drive/"replay.npz") as z:
        d = {k: z[k] for k in ("boxes", "offsets", "times", "T")}
    i, scenes = int(np.flatnonzero(d["T"] == token)[0]), {}
    times = d["times"][i, 4:]
    for mode, _, _ in ROWS:
        file, = (Path(runs)/mode/system).glob(f"*_{drive}.npz")
        with np.load(file) as z:
            trace, side = z["trace"][i], int(z["side"][i])
        again, _, boxes = rc.clip(d, i, trace, rc.MODES[mode])
        assert again == side, "the drawing and the score disagree"
        x, y, yaw, speed = (np.interp(times, np.arange(61)*.1, np.unwrap(c) if k == 2 else c)
                            for k, c in enumerate(trace[:, :4].T))
        cars = [{n: b for (n, j), b in boxes.items() if j == frame} for frame in range(61)]
        ego = [rc.ego_rectangle(*p) for p in zip(x, y, yaw)]
        hits = [{n for n, b in c.items() if rc.rectangle(*e).intersects(rc.rectangle(*b))} for e, c in zip(ego, cars)]
        scenes[mode] = dict(ego=ego, cars=cars, hits=hits, speed=speed, start=(x[0], y[0], yaw[0]), side=side)
    a, b = scenes["recorded"]["cars"], scenes["reacting"]["cars"]
    held = {n for j in range(61) for n in a[j].keys() & b[j].keys() if np.hypot(*np.subtract(a[j][n][:2], b[j][n][:2])) > .3}
    return times, scenes, held


def draw(times, scenes, held, area, view=VIEW):
    """Yield one image per frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from PIL import Image
    from round9.recheck import shapely
    from v7 import recheck as rc
    x0, y0, yaw = scenes["recorded"]["start"]
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    ring = lambda g: (np.asarray(g.exterior.coords)[:, :2] - (x0, y0))@turn

    def car(ax, box, color, order):
        """The box as scored, with a windscreen to show which way the vehicle faces."""
        x, y, yaw, length, width = box
        glass = x + .17*length*np.cos(yaw), y + .17*length*np.sin(yaw), yaw, .14*length, .78*width
        return [ax.add_patch(Polygon(ring(rc.rectangle(*box)), fc=color, ec="white", lw=1, zorder=order)),
                ax.add_patch(Polygon(ring(rc.rectangle(*glass)), fc=GLASS, zorder=order))]
    near = [g for k in area.query(shapely.box(x0 - 80, y0 - 80, x0 + 80, y0 + 80)) for g in shapely.get_parts(area.geometries[k])]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.75), dpi=100)
    fig.subplots_adjust(.012, .075, .988, .945, hspace=.16)
    clock = fig.text(.988, .022, "", ha="right", color=TEXT, fontsize=12)
    fig.text(.012, .022, "Same planner and controller (R1), same start. Selected Las Vegas test clip.", color=MUTED, fontsize=10)
    status = []
    for ax, (mode, name, _) in zip(axes, ROWS):
        for g in near:
            ax.add_patch(Polygon(ring(g), fc=ROAD, ec="white", lw=.7))
        ax.set(xlim=view[:2], ylim=view[2:], aspect="equal", xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_color("#d9d9d9")
        ax.set_title(name, loc="left", fontsize=12, color=TEXT)
        status.append(ax.set_title("", loc="right", fontsize=12))
    axes[1].plot([view[0] + 1, view[0] + 6], [view[2] + 1]*2, color=TEXT, lw=2)
    axes[1].text(view[0] + 6.5, view[2] + 1, "5 m", va="center", fontsize=10, color=TEXT)
    met = {mode: False for mode in scenes}
    for t in range(61):
        fresh = []
        for ax, note, (mode, _, words) in zip(axes, status, ROWS):
            s = scenes[mode]
            for n, box in s["cars"][t].items():
                fresh += car(ax, box, HELD if n in held else CAR, 2 if n in held else 1)
                if n in s["hits"][t] and t:  # drawn over the ego vehicle, which would hide it
                    met[mode] = True
                    fresh.append(ax.add_patch(Polygon(ring(rc.rectangle(*box)), fc="none", ec=HIT, lw=2.5, zorder=5)))
            fresh += car(ax, s["ego"][t], EGO, 3)
            slowed = mode == "reacting" and any(np.hypot(*np.subtract(s["cars"][t][n][:2], scenes["recorded"]["cars"][t][n][:2])) > .5
                                                for n in held if n in s["cars"][t] and n in scenes["recorded"]["cars"][t])
            note.set_text(words if met[mode] or slowed else "")
            note.set_color(HIT if met[mode] else TEXT)
        clock.set_text(f"{times[t]:.1f} s")
        page = io.BytesIO()
        fig.savefig(page, facecolor="white")
        yield Image.open(page).convert("RGB")
        for artist in fresh:
            artist.remove()
    plt.close(fig)


def main(drives, runs, map_path, out="figures/reacting.gif"):
    from PIL import Image
    from round9.recheck import read_area
    pages = list(draw(*load(drives, runs), read_area(map_path)[0]))
    palette = Image.new("RGB", (pages[0].width, 2*pages[0].height))
    palette.paste(pages[0], (0, 0))
    palette.paste(pages[-1], (0, pages[0].height))
    palette = palette.quantize(128, dither=Image.Dither.NONE)
    pages = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pages]
    pages[0].save(out, save_all=True, append_images=pages[1:], duration=[100]*60 + [2500], loop=0, disposal=1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
