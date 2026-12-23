"""Round 9 recomputed from the saved traces, without the repository's code (docs/round9_plan.md: "Independently
recompute from raw outputs before publishing results/round9_decision.csv").

    python round9/recheck.py DRIVES SCORES MAP MANIFEST [RESULTS]

DRIVES    the ingested drives, <drive>/replay.npz
SCORES    the saved replays, <run>/<number>_<drive>.npz
MAP       the city's map.gpkg
MANIFEST  results/round9_test_ingest.json
RESULTS   the folder of round9_scores.csv, round9_systems.csv and round9_decision.csv, to compare with

Definitions follow docs/round7_plan.md, round8_plan.md and round9_plan.md. Rectangles and the map area are handled
by shapely and the projection by pyproj, which the locked environment does not have: run it elsewhere. Written and
tested on Boston development drives before any Las Vegas outcome was read.
"""
import csv
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pyproj
import shapely

SEEDS = (17, 37, 73)
RUNS = {"R0": [f"R0_{s}" for s in SEEDS], "R1": [f"R1_{s}" for s in SEEDS], "G": [f"G_{s}" for s in SEEDS],
        "P": ["P"]*3}  # P has one replay, which stands for every seed
PAIRS = {"C1": ("R0", "R1"), "C2": ("R1", "G"), "C3": ("R1", "P")}  # reference, candidate
ROWS = [("all", "mean_error"), ("all", "final_error"), ("moving", "mean_error"), ("all", "overlap"), ("all", "off_map"),
        ("hold", "reaches_2m"), ("near", "reaches_2m"), ("rolling", "reaches_2m"), ("all", "progress"),
        ("all", "jerk_rms"), ("on_map", "mean_error"), ("all", "contact_ahead"), ("all", "contact_other")]
SAVED = ("mean_error", "final_error", "overlap", "off_map", "reaches_2m", "progress", "jerk_rms", "accel_rms", "distance")
EVENTS = ("overlap", "off_map", "reaches_2m")
LENGTH, WIDTH, CENTRE = 5., 2., 1.4  # the ego box, and how far its centre lies ahead of the rear axle
TICK = .1


# ---------------------------------------------------------------- one drive

def read_area(path):
    """The drivable area: polygons of the lanes, connectors and intersections, in metres."""
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    metres = dict(db.execute("select key, value from meta"))["projectedCoordSystem"]
    to_metres = pyproj.Transformer.from_crs("epsg:4326", metres, always_xy=True).transform
    shapes = []
    for table in ("lanes_polygons", "gen_lane_connectors_scaled_width_polygons", "intersections"):
        for blob, in db.execute(f"select geom from {table}"):
            envelope = (0, 32, 48, 48, 64)[blob[3] >> 1 & 7]  # GeoPackage header, then plain WKB
            shapes.append(shapely.from_wkb(blob[8 + envelope:]))
    db.close()
    shapes = shapely.transform(np.array(shapes), lambda p: np.column_stack(to_metres(p[:, 0], p[:, 1])))
    bad = ~shapely.is_valid(shapes)
    shapes[bad] = shapely.make_valid(shapes[bad])
    return shapely.STRtree(shapes), dict(polygons=len(shapes), repaired=int(bad.sum()), projection=metres)


def rectangles(x, y, yaw, length, width):
    c, s = np.cos(yaw), np.sin(yaw)
    along = np.stack([length, length, -length, -length], -1)/2
    across = np.stack([-width, width, width, -width], -1)/2
    return shapely.polygons(np.stack([x[:, None] + along*c[:, None] - across*s[:, None],
                                      y[:, None] + along*s[:, None] + across*c[:, None]], -1))


def at(trace, times):
    """The rear-axle pose at the logged times. The last step is prolonged for a log a little longer than 6 s."""
    knots = np.append(np.arange(trace.shape[1])*TICK, 7.)
    longer = np.concatenate([trace[:, :, :3], trace[:, -1:, :3] + 10*(trace[:, -1:, :3] - trace[:, -2:-1, :3])], 1)
    return np.stack([[np.interp(t, knots, column) for column in clip.T] for clip, t in zip(longer, times)]).swapaxes(1, 2)


def vehicles(log):
    """Clip, tick and box of every logged vehicle after the start."""
    frame = np.repeat(np.arange(len(log["offsets"]) - 1), np.diff(log["offsets"]))
    clip, tick = np.divmod(frame, 65)
    keep = tick > 4
    return clip[keep], tick[keep] - 4, log["boxes"][keep, 1:]


def measure(trace, log, traffic, area):
    """The metrics of one replay of one drive, per clip."""
    ego, truth = at(trace, log["times"][:, 4:]), log["poses"][:, 4:]
    gap = np.hypot(ego[:, 1:, 0] - truth[:, 1:, 0], ego[:, 1:, 1] - truth[:, 1:, 1])
    moved = np.hypot(np.diff(ego[:, :, 0]), np.diff(ego[:, :, 1]))
    path = np.c_[np.zeros(len(ego)), np.hypot(np.diff(truth[:, :, 0]), np.diff(truth[:, :, 1])).cumsum(1)]
    nearest = ((truth[:, :, :2] - ego[:, -1:, :2])**2).sum(2).argmin(1)
    acceleration = trace[:, :, 5]
    # first contact
    clip, tick, box = traffic
    pose = ego[clip, tick]
    cx, cy = pose[:, 0] + CENTRE*np.cos(pose[:, 2]), pose[:, 1] + CENTRE*np.sin(pose[:, 2])
    close = np.flatnonzero(np.hypot(box[:, 0] - cx, box[:, 1] - cy) <=
                           np.hypot(LENGTH, WIDTH)/2 + np.hypot(box[:, 3], box[:, 4])/2 + .01)
    full = np.full(len(close), 1.)
    touch = close[shapely.intersects(rectangles(cx[close], cy[close], pose[close, 2], LENGTH*full, WIDTH*full),
                                     rectangles(*box[close].T))]
    first = np.full(len(ego), 99)
    np.minimum.at(first, clip[touch], tick[touch])
    now = touch[tick[touch] == first[clip[touch]]]
    ahead = np.zeros(len(ego), bool)
    ahead[clip[now][(box[now, 0] - cx[now])*np.cos(pose[now, 2]) + (box[now, 1] - cy[now])*np.sin(pose[now, 2]) > 0]] = True
    # rear axle outside the map after the start
    on = np.zeros((len(ego), 61), bool)
    on.reshape(-1)[area.query(shapely.points(ego[:, :, :2].reshape(-1, 2)), predicate="intersects")[0]] = True
    return dict(mean_error=gap.mean(1), final_error=gap[:, -1], overlap=first < 99, off_map=~on[:, 1:].all(1),
                reaches_2m=np.hypot(ego[:, :, 0] - ego[:, :1, 0], ego[:, :, 1] - ego[:, :1, 1]).max(1) >= 2,
                progress=path[np.arange(len(ego)), nearest], distance=moved.sum(1),
                jerk_rms=np.sqrt(((np.diff(acceleration)/TICK)**2).mean(1)),
                accel_rms=np.sqrt((acceleration[:, 1:]**2).mean(1)),
                contact_ahead=(first < 99) & ahead, contact_other=(first < 99) & ~ahead)


def motion(trace, log):
    """Largest violations of the replay's vehicle model: start, limits and integration."""
    x, y, yaw, v, steer, a = np.moveaxis(trace, 2, 0)
    start = np.hypot(*(log["poses"][:, 4, :2] - log["poses"][:, 3, :2]).T)/-log["times"][:, 3]
    travel = (v[:, 1:] + v[:, :-1])/2*TICK
    turn = travel*np.tan(steer[:, 1:])/3.
    middle = yaw[:, :-1] + turn/2
    rise = np.where(v[:, 1:] > 0, np.diff(a), 0)  # braking that ends at rest may stop at once
    return dict(start=max(abs(trace[:, 0, :3] - log["poses"][:, 4]).max(), abs(v[:, 0] - start).max()),
                position=max(abs(np.diff(x) - travel*np.cos(middle)).max(), abs(np.diff(y) - travel*np.sin(middle)).max()),
                heading=abs(np.diff(yaw) - turn).max(), speed=abs(np.diff(v) - a[:, 1:]*TICK).max(),
                acceleration=max(a.max() - 2.5, -5 - a.min()), jerk=max(rise.max(), -np.diff(a).min())/TICK - 4,
                steering=max(abs(steer).max() - .55, abs(np.diff(steer)).max() - .055), backwards=-v.min())


def cohorts(log):
    """Groups of clips by the logged start speed and the logged displacement."""
    xy = log["poses"][:, :, :2]
    speed = np.hypot(*(xy[:, 4] - xy[:, 3]).T)/-log["times"][:, 3]
    reach = np.hypot(xy[:, 4:, 0] - xy[:, 4:5, 0], xy[:, 4:, 1] - xy[:, 4:5, 1]).max(1)
    rest, start = speed < .5, (speed < .5) & (reach >= 2)
    return dict(all=np.full(len(speed), True), moving=~rest, hold=rest & (reach <= .5), near=start & (speed < .1),
                rolling=start & (speed >= .1), on_map=log["on_map"].astype(bool))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- all drives

def recompute(drives, scores, area, manifest):
    """Every clip of every run: my metrics, the cohorts, and how far the saved metrics are from mine."""
    runs = list(dict.fromkeys(r for names in RUNS.values() for r in names))
    mine, groups, parents = {r: [] for r in runs}, [], []
    gaps = {r: dict.fromkeys(SAVED, 0.) for r in runs}
    flips = {r: dict.fromkeys((*EVENTS, "side"), 0) for r in runs}
    worst, stamps = {}, set()
    for k, record in enumerate(manifest["drives"]):
        name = record["parent"]
        source = Path(drives)/name/"replay.npz"
        assert sha256(source) == record["hashes"]["replay"], f"changed input {name}"
        with np.load(source) as z:
            log = {key: z[key] for key in z.files}
        assert len(log["T"]) == record["clips"] == len(set(log["T"].tolist())) and set(log["parent"].tolist()) == {name}
        traffic = vehicles(log)
        groups.append(cohorts(log))
        parents += [name]*record["clips"]
        for r in runs:
            with np.load(Path(scores)/r/f"{k + 1:03d}_{name}.npz") as z:
                saved = {key: z[key] for key in z.files}
            for key in ("T", "S", "parent"):
                assert np.array_equal(saved[key], log[key]), f"{r} {name}: other clips"
            stamps.add(saved["stamp"].item())
            trace = saved["trace"]
            assert trace.shape == (record["clips"], 61, 6) and trace.dtype == np.float64 and np.isfinite(trace).all()
            m = {key: value.astype(float) for key, value in measure(trace, log, traffic, area).items()}
            mine[r].append(m)
            for key in SAVED:
                gaps[r][key] = max(gaps[r][key], float(abs(saved[key] - m[key]).max()))
            for key in EVENTS:
                flips[r][key] += int((saved[key] != m[key]).sum())
            flips[r]["side"] += int((saved["side"] != m["contact_ahead"] + 2*m["contact_other"]).sum())
            for key, value in motion(trace, log).items():
                worst[key] = max(worst.get(key, -np.inf), float(value))
    assert len(stamps) == 1, "outputs of several runs"
    join = lambda parts: {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    return dict(metrics={r: join(v) for r, v in mine.items()}, groups=join(groups), drive=np.array(parents), gaps=gaps,
                flips=flips, motion=worst, stamp=stamps.pop())


def interval(difference, drive, seed=20261212, draws=5000):
    """Clip-weighted mean and the 95% percentile interval from resampling whole drives."""
    names = sorted(set(drive.tolist()))
    member = drive[None] == np.array(names)[:, None]
    total, clips = member@difference, member.sum(1)
    picked = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    times = np.stack([np.bincount(row, minlength=len(names)) for row in picked])
    means = np.sort(times@total/(times@clips))
    ends = []
    for share in (.025, .975):
        place = share*(draws - 1)
        low = int(place)
        ends.append(means[low] + (place - low)*(means[low + 1] - means[low]))
    each = total/clips
    return dict(estimate=float(difference.mean()), low=float(ends[0]), high=float(ends[1]), clips=len(difference),
                drives=len(names), lower=int((each < -1e-6).sum()), tied=int((abs(each) <= 1e-6).sum()),
                higher=int((each > 1e-6).sum()))


def contrast(data, reference, candidate, cohort, metric, seeds=(0, 1, 2), **options):
    """Candidate minus reference on the same clips, after averaging the seeds within each clip."""
    pick = data["groups"][cohort]
    a, b = (np.mean([data["metrics"][RUNS[s][i]][metric] for i in seeds], 0)[pick] for s in (reference, candidate))
    return dict(interval(b - a, data["drive"][pick], **options), reference=float(a.mean()), candidate=float(b.mean()))


def verdicts(value):
    """The registered rules. value(comparison, cohort, metric) gives a contrast."""
    rules = {"C1": [("overlap", "all", "high", lambda v: v < 0), ("reaches_2m", "hold", "high", lambda v: v <= .015),
                    ("off_map", "all", "estimate", lambda v: v <= .005), ("mean_error", "all", "estimate", lambda v: v <= .05),
                    ("reaches_2m", "near", "estimate", lambda v: v >= -.02)],
             "C2": [("mean_error", "all", "high", lambda v: v < 0), ("overlap", "all", "estimate", lambda v: v <= .005),
                    ("off_map", "all", "estimate", lambda v: v <= .005), ("reaches_2m", "hold", "high", lambda v: v <= .015),
                    ("contact_ahead", "all", "estimate", lambda v: v <= .005)]}
    out, checks = {}, []
    for name, lines in rules.items():
        rows = [(value(name, cohort, metric), metric, cohort, stat, rule) for metric, cohort, stat, rule in lines]
        passed = [bool(rule(c[stat])) for c, _, _, stat, rule in rows]
        checks += [(name, metric, cohort, stat, c[stat], ok) for (c, metric, cohort, stat, _), ok in zip(rows, passed)]
        usable = all(np.isfinite(c[stat]) and c["drives"] >= 2 for c, _, _, stat, _ in rows)
        out[name] = "descriptive" if name == "C2" and out["C1"] != "confirmed" else "inconclusive" if not usable else \
            "rejected" if not all(passed[1:]) else "confirmed" if passed[0] else "not confirmed"
    return dict(out, C3="descriptive"), checks


def compare(data, results):
    """Every number of the three published tables against mine. Returns counts and the largest gap."""
    read = lambda name: list(csv.DictReader((Path(results)/name).open(encoding="utf-8", newline="")))
    labels = {"all_seeds": (0, 1, 2), "seeds_37_and_73": (1, 2), "seed_17": (0,), "seed_37": (1,), "seed_73": (2,)}
    largest, values, counts = 0., 0, 0
    scores = read("round9_scores.csv")
    assert {(r["comparison"], r["seeds"], r["cohort"], r["metric"]) for r in scores} == {
        (c, s, *row) for c in PAIRS for s in labels for row in ROWS if data["groups"][row[0]].any()}, "other rows"
    for r in scores:
        assert (r["reference"], r["candidate"]) == PAIRS[r["comparison"]]
        c = contrast(data, *PAIRS[r["comparison"]], r["cohort"], r["metric"], labels[r["seeds"]])
        for column, key in (("reference_value", "reference"), ("candidate_value", "candidate"),
                            ("difference", "estimate"), ("low", "low"), ("high", "high")):
            largest, values = max(largest, abs(float(r[column]) - c[key])), values + 1
        for column, key in (("clips", "clips"), ("drives", "drives"), ("drives_lower", "lower"), ("drives_tied", "tied"),
                            ("drives_higher", "higher")):
            assert int(r[column]) == c[key], (r, c)
            counts += 1
    systems = read("round9_systems.csv")
    assert {(r["system"], r["cohort"], r["metric"]) for r in systems} == {
        (s, *row) for s in RUNS for row in ROWS if data["groups"][row[0]].any()}, "other rows"
    for r in systems:
        pick = data["groups"][r["cohort"]]
        each = [data["metrics"][run][r["metric"]][pick].mean() for run in RUNS[r["system"]]]
        assert (int(r["clips"]), int(r["drives"])) == (pick.sum(), len(set(data["drive"][pick].tolist())))
        counts += 2
        for column, x in (("pooled", np.mean(each)), *zip(("seed_17", "seed_37", "seed_73"), each)):
            largest, values = max(largest, abs(float(r[column]) - x)), values + 1
    decided, checks = verdicts(lambda name, cohort, metric: contrast(data, *PAIRS[name], cohort, metric))
    decision = read("round9_decision.csv")
    assert {r["comparison"]: r["passed"] for r in decision if r["criterion"] == "verdict"} == decided, "other verdicts"
    lines = [r for r in decision if r["criterion"] != "verdict"]
    assert len(lines) == len(checks) == 10
    for r, (name, metric, cohort, stat, x, ok) in zip(lines, checks):
        assert (r["comparison"], r["metric"], r["cohort"], r["statistic"], r["passed"]) == (
            name, metric, cohort, dict(estimate="difference").get(stat, stat), str(ok)), r
        largest, values = max(largest, abs(float(r["value"]) - x)), values + 1
    return dict(numbers=values, counts=counts, largest_gap=largest)


def main(drives, scores, map_path, manifest, results=None):
    area, about = read_area(map_path)
    data = recompute(drives, scores, area, json.loads(Path(manifest).read_text(encoding="utf-8")))
    print("map", about, "\nclips", len(data["drive"]), "drives", len(set(data["drive"].tolist())),
          "cohorts", {k: int(v.sum()) for k, v in data["groups"].items()})
    print("largest gap between saved and recomputed metrics",
          {k: f"{max(g[k] for g in data['gaps'].values()):.1e}" for k in SAVED})
    print("clips whose saved event differs", {r: f for r, f in data["flips"].items() if any(f.values())} or "none")
    print("vehicle model, largest violation", {k: f"{v:.1e}" for k, v in data["motion"].items()})
    if results:
        print("published tables", compare(data, results))
    decided, checks = verdicts(lambda name, cohort, metric: contrast(data, *PAIRS[name], cohort, metric))
    for name, metric, cohort, stat, x, ok in checks:
        print(f"{name} {metric:14} {cohort:5} {stat:9} {x:+.5f} {'pass' if ok else 'FAIL'}")
    print("verdicts", decided)
    return data


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
