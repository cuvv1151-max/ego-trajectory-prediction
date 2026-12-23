"""One Las Vegas test clip driven twice by the same planner: with the pursuit tracker (R0) and with the hold-rule
MPC (R1). The clip was picked by hand after the round was decided, as an illustration (docs/replay_demo.md).

    python -m round9.animate DRIVES SCORES MAP [OUT]     # figures/mpc.gif

DRIVES, SCORES and MAP as for round9/recheck.py. Needs shapely and pyproj, like that program.
"""
import io
import sys
from pathlib import Path

import numpy as np

DRIVE, TOKEN, SEED = "2021.05.20.18.55.21_veh-27", "3848f14bbc605be4", 17
ARMS = (("R0", "Pursuit tracker", "#d95f02"), ("R1", "Hold-rule MPC", "#257de0"))
TEXT, MUTED, ROAD, CAR, GLASS, HIT = "#191919", "#666666", "#e6e6e6", "#8c8c8c", "#4d4d4d", "#c0261c"
VIEW = (-7, 45, -7.2, 7.2)  # metres ahead of and beside the start


def load(drives, scores):
    """The logged vehicles at each of the 61 frames, and both ego tracks at the logged times."""
    from round9 import recheck as rc
    with np.load(Path(drives)/DRIVE/"replay.npz") as z:
        i = int(np.flatnonzero(z["T"] == TOKEN)[0])
        times, ends, boxes = z["times"][i, 4:], z["offsets"][i*65 + 4:i*65 + 66], z["boxes"]
    cars = [boxes[a:b, 1:] for a, b in zip(ends[:-1], ends[1:])]
    egos = {}
    for system, _, _ in ARMS:
        file, = (Path(scores)/f"{system}_{SEED}").glob(f"*_{DRIVE}.npz")
        with np.load(file) as z:
            assert z["T"][i] == TOKEN
            trace, saved = z["trace"][i], bool(z["overlap"][i])
        pose = rc.at(trace[None], times[None])[0]
        x, y, yaw = pose.T
        box = rc.rectangles(x + rc.CENTRE*np.cos(yaw), y + rc.CENTRE*np.sin(yaw), yaw, np.full(61, rc.LENGTH),
                            np.full(61, rc.WIDTH))
        hit = [rc.shapely.intersects(b, rc.rectangles(*c.T)) for b, c in zip(box, cars)]
        assert any(h.any() for h in hit[1:]) == saved, "the drawing and the score disagree"
        egos[system] = dict(pose=pose, speed=trace[:, 3], hit=hit)
    return times, cars, egos


def draw(times, cars, egos, area):
    """Yield one image per frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from PIL import Image
    from round9 import recheck as rc
    x0, y0, yaw = egos["R0"]["pose"][0]
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    local = lambda p: (np.asarray(p)[:, :2] - (x0, y0))@turn
    ring = lambda g: local(g.exterior.coords)

    def car(ax, x, y, yaw, length, width, color, order):
        """The box as scored, with a windscreen to show which way the vehicle faces."""
        front = x + .17*length*np.cos(yaw), y + .17*length*np.sin(yaw)
        body, glass = rc.rectangles(*np.array([(x, y, yaw, length, width), (*front, yaw, .14*length, .78*width)]).T)
        return [ax.add_patch(Polygon(ring(body), fc=color, ec="white", lw=1, zorder=order)),
                ax.add_patch(Polygon(ring(glass), fc=GLASS, zorder=order))]
    around = rc.shapely.box(x0 - 80, y0 - 80, x0 + 80, y0 + 80)
    near = [g for k in area.query(around) for g in rc.shapely.get_parts(area.geometries[k])]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.75), dpi=100)
    fig.subplots_adjust(.012, .075, .988, .945, hspace=.16)
    clock = fig.text(.988, .022, "", ha="right", color=TEXT, fontsize=12)
    fig.text(.012, .022, "Same planner, same start. Other cars replay their recorded tracks. Selected Las Vegas "
             "test clip.", color=MUTED, fontsize=10)
    moving = []
    for ax, (system, name, color) in zip(axes, ARMS):
        for g in near:
            ax.add_patch(Polygon(ring(g), fc=ROAD, ec="white", lw=.7))
        ax.set(xlim=VIEW[:2], ylim=VIEW[2:], aspect="equal", xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_color("#d9d9d9")
        ax.set_title(f"{name} ({system})", loc="left", fontsize=12, color=TEXT)
        moving.append(ax.set_title("", loc="right", fontsize=12))
    axes[1].plot([39.5, 44.5], [5.6, 5.6], color=TEXT, lw=2)
    axes[1].text(39.1, 5.6, "5 m", ha="right", va="center", fontsize=10, color=TEXT)
    for t in range(61):
        fresh = []
        for ax, status, (system, _, color) in zip(axes, moving, ARMS):
            ego = egos[system]
            for box, hit in zip(cars[t], ego["hit"][t]):
                fresh += car(ax, *box, CAR, 1)
                if hit:  # drawn over the ego, which would hide it
                    shape = ring(rc.rectangles(*box[:, None])[0])
                    fresh.append(ax.add_patch(Polygon(shape, fc="none", ec=HIT, lw=2.5, zorder=4)))
            path = local(ego["pose"][:t + 1])
            fresh += ax.plot(*path.T, color=color, lw=2, solid_capstyle="round", zorder=2)
            x, y, yaw = ego["pose"][t]
            fresh += car(ax, x + rc.CENTRE*np.cos(yaw), y + rc.CENTRE*np.sin(yaw), yaw, rc.LENGTH, rc.WIDTH, color, 3)
            touches = bool(ego["hit"][t].any())
            status.set_text(f"{'overlaps the car ahead, ' if touches else ''}{ego['speed'][t]:.1f} m/s")
            status.set_color(HIT if touches else TEXT)
        clock.set_text(f"{times[t]:.1f} s")
        page = io.BytesIO()
        fig.savefig(page, facecolor="white")
        yield Image.open(page).convert("RGB")
        for artist in fresh:
            artist.remove()
    plt.close(fig)


def main(drives, scores, map_path, out="figures/mpc.gif"):
    from PIL import Image
    from round9 import recheck as rc
    pages = list(draw(*load(drives, scores), rc.read_area(map_path)[0]))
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
