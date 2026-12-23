"""Round 9 scoring: replays, planning time and the registered verdicts (docs/round9_amendment03.md).

    python -m round9.score verify BOSTON_MAP SINGAPORE_MAP VEGAS_MAP [JOBS]
    python -m round9.score run VEGAS_MAP [JOBS]
    python -m round9.score status
    python -m round9.score latency VEGAS_MAP
    python -m round9.score report

verify   Development data only, in the locked environment. Reproduces the stored seed 17 development
         replays of R0, R1, G and P through this code, checks the per-drive cache layout, and drives
         invented clips on the Las Vegas map. Writes results/round9_scoring_check.json. Reads no Las
         Vegas log or cache. A repeated call with the same code and environment keeps a passed record.
run      Replays every system on the 100 test drives, one drive at a time. Refuses without the public
         lock, the public ingest manifest, this code on main and a passed verify. Prints counts and run
         time only. Finished drives are kept, so an interrupted run continues where it stopped.
status   Counts finished drives. Reads no outcome.
latency  Planning time on two CPU threads, after the replays, on 100 test clips fixed by a seed.
report   Refuses unless every replay is there. Applies the registered rules once and writes
         results/round9_{scores,systems,decision}.csv and results/round9_run.json.

The code lives outside src, experiments and tools because the lock refuses unknown sources there. It
imports the locked modules and changes none of them.
"""
import csv
import hashlib
import io
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType

import numpy as np
import torch

from experiments import round65_calibrate as calibrate, v2_data, v2_latency as harness
from experiments.history55 import SEEDS, Dynamic
from experiments.history59 import Mix
from experiments.round6 import save_atomic
from experiments.round6_report import cohorts
from experiments.round7_confirm import ROWS, contact_side, keyed, passes
from experiments.round7_mpc import METRICS
from experiments.round8_mpc import CONFIG
from experiments.round9_prelock import verdict
from experiments.v2_p2_dev import model_path
from src.datasets.route import length, read_groups, route_ahead
from src.datasets.scene_context import Lights, MapIndex, map_tokens, scene_tokens
from src.datasets.v2_samples import logged_context
from src.evaluation.replay import stats
from src.features import hdmap
from src.models import mpc, mpc_hold
from src.models.pdm_closed import PDMClosed, Road, centerline, read_limits
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import FRAMES, REPLAN, TICKS, V1Policy, run_v2
from src.simulation.v2_lazy import K, M, LazyHybrid, Rows, subset
from src.simulation.v2_policy import load_model
from tools import round9_batch as batch, round9_ingest as ingest, round9_lock as lock, round9_map as vegas
from tools.round9_split import ROOT, SPLIT, published, read, require, sha

OUT = ROOT/"artifacts/v2/vegas_scores"
CODE = "round9/score.py"
OWN = (CODE, "round9/__init__.py", "docs/round9_amendment03.md", "tests/test_round9_score.py")
MANIFEST = "results/round9_test_ingest.json"
CHECK = "results/round9_scoring_check.json"
THREADS = 2  # for every replay and timing, so results do not depend on JOBS
PLANS = TICKS//REPLAN  # planning calls per clip
RUNS = (*(("G", s) for s in SEEDS), ("P", 0), *(("R1", s) for s in SEEDS), *(("R0", s) for s in SEEDS))

# Registered in docs/round9_plan.md. The guard order is that of experiments.round9_prelock.verdict.
WANTED = (*ROWS, ("all", "contact_ahead"), ("all", "contact_other"))
PAIRS = {"C1": ("R0", "R1"), "C2": ("R1", "G"), "C3": ("R1", "P")}
PRIMARY = {"C1": ("all", "overlap", "high", "<", 0.), "C2": ("all", "mean_error", "high", "<", 0.)}
GUARDS = {"C1": (("hold", "reaches_2m", "high", "<=", .015), ("all", "off_map", "difference", "<=", .005),
                 ("all", "mean_error", "difference", "<=", .05), ("near", "reaches_2m", "difference", ">=", -.02)),
          "C2": (("all", "overlap", "difference", "<=", .005), ("all", "off_map", "difference", "<=", .005),
                 ("hold", "reaches_2m", "high", "<=", .015), ("all", "contact_ahead", "difference", "<=", .005))}

# verify: fixed in docs/round9_amendment03.md before it runs in the locked environment.
CHECK_SEED = 17
CLOSE = 1e-4  # a clip agrees when every metric is this close to its stored replay
SHARE = .99  # share of clips that must agree
SHARE_FIRST = .9  # the same for G on one drive, which has few clips
MEAN = .001  # largest difference in the mean of any metric
TIMED = 100  # clips timed after the warm-up


# ---------------------------------------------------------------- systems

def bound(fn, **names):
    """fn with some of its global names replaced and its module untouched, as in tools/round9_map.py."""
    return FunctionType(fn.__code__, dict(fn.__globals__, **names), fn.__name__, fn.__defaults__, fn.__closure__)


class City:
    """One map, read once and shared by every system."""

    def __init__(self, map_path, read_map):
        self.path = Path(map_path)
        self.layers = read_map(self.path)
        groups = read_groups(self.path)
        self.index = MapIndex.build(self.layers[0], groups)
        self.rings = list(self.layers[1].values()) + self.layers[2]
        self.area = mpc.Drivable(self.rings)
        self.road = Road(self.layers[0], self.layers[3], groups, self.index, self.area, read_limits(self.path))


def r0_policy(seed, city):
    """The calibrated switch of experiments.round65_calibrate.policy on the city's layers. The locked
    constructor reads the map itself and knows no Las Vegas zone, so it is handed the map already read."""
    class Mapped(Mix):
        __init__ = bound(Dynamic.__init__, read_map=lambda path: city.layers)
    return bound(calibrate.policy, Mix=Mapped)(seed, city.path, "calibrated")


class Counted:
    """A run_v2 planner that counts the clips it plans for."""

    def __init__(self, planner):
        self.planner, self.clips = planner, 0

    def plan(self, context):
        self.clips += len(context.state)
        return self.planner.plan(context)


class System:
    """R0, R1, G or P of docs/round9_plan.md with one seed. P has no seed."""

    def __init__(self, name, seed, city):
        self.name, self.seed, self.city = name, seed, city
        if name != "P":
            self.v1 = r0_policy(seed, city)
        if name == "G":
            self.model, saved = load_model(model_path("D_route", seed))
            require((saved["seed"], saved["variant"]) == (seed, "route"), "Unexpected diffusion model")

    def planner(self, d, lights, routes):
        if self.name == "P":
            return PDMClosed(self.city.road, lights, routes)
        p = self.v1
        require(set(p.gate["drives"]).isdisjoint(d["parent"]), "The start gate was trained on this drive")
        p.variant, p.active, p.world, p.weights = "switch", [], [], []
        v1 = Counted(V1Policy(p))
        if self.name == "G":
            return LazyHybrid(v1, self.model, self.city.index, lights, routes, seed=self.seed)
        return v1

    def executor(self, d):
        if self.name in ("R0", "P"):
            return Pursuit()
        return mpc_hold.make("H2", self.city.area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)

    def replay(self, d, lights, routes):
        """The trace and per-clip metrics of one set of clips."""
        planner, executor = self.planner(d, lights, routes), self.executor(d)
        start = time.perf_counter()
        trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.perf_counter() - start
        values = stats(trace, d, self.city.rings)
        out = dict(trace=trace, side=contact_side(trace, d), seconds=seconds, plans=PLANS*len(trace),
                   **{k: values[k] for k in METRICS})
        if self.name == "P":
            out.update(planner.fallbacks)
        else:
            out["r0_plans"] = (planner.v1 if self.name == "G" else planner).clips
        return out


# ---------------------------------------------------------------- drives

def load_drive(folder, record, inputs=True):
    """One drive in the layout of tools/round9_ingest.py, checked against its manifest record:
    the clips, their traffic lights and their routes."""
    for name, expected in record["hashes"].items():
        require(ingest.digest(folder/f"{name}.npz") == expected, f"Cache drift: {folder.name} {name}")
    with np.load(folder/"replay.npz") as z:
        d = {k: z[k] for k in z.files}
    require(len(d["T"]) == record["clips"] and set(d["parent"].tolist()) == {record["parent"]},
            f"Unexpected clips: {folder.name}")
    if not inputs:
        return d, None, None
    lights = Lights.load(folder/"signals.npz", d)
    with np.load(folder/"routes.npz") as z:
        np.testing.assert_array_equal(z["T"], d["T"])
        flat, offsets = z["roadblocks"], z["offsets"]
    return d, lights, [tuple(flat[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:])]


def output(system, seed, k, parent):
    return OUT/(system if system == "P" else f"{system}_{seed}")/f"{k + 1:03d}_{parent}.npz"


def stamp():
    """Identifies the lock, the ingest and this code. Every output carries it."""
    parts = {p: sha(p) for p in (lock.LOCK, MANIFEST, CODE)}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def saved(path, identity, record):
    """Whether a finished output exists; refuses one of another lock, ingest or code."""
    if not path.exists():
        return False
    with np.load(path) as z:
        require(z["stamp"].item() == identity and len(z["T"]) == record["clips"],
                f"{path.parent.name}/{path.name} belongs to another run")
    return True


def differences(want, got, name=""):
    if isinstance(want, dict) and isinstance(got, dict):
        return [line for k in sorted(set(want) | set(got))
                for line in differences(want.get(k), got.get(k), f"{name}.{k}" if name else k)]
    return [] if want == got else [f"  {name}: locked {want!r}, now {got!r}"]


def locked(action, map_path):
    """The registered lock check (tools/round9_lock.py). If the rebuilt lock differs, names the fields."""
    try:
        lock.run(action, Path(map_path))
    except ValueError as reason:
        rebuilt = str(reason) == "Missing lock or drift"
        lines = differences(read(lock.LOCK), lock.build(Path(map_path))) if rebuilt else []
        raise SystemExit("\n".join([f"The round 9 lock check failed: {reason}", *lines]))


def gate(map_path):
    """Nothing is replayed without the registered lock, the published manifest, this code on main and a
    passed verify of the same code."""
    locked("public", map_path)
    manifest = read(MANIFEST)
    require(manifest["lock"] == sha(lock.LOCK), "The ingest belongs to another lock")
    require([r["parent"] for r in manifest["drives"]] == read(SPLIT)["assignments"]["test"], "Unexpected drives")
    try:
        published([MANIFEST, *OWN])
    except (ValueError, subprocess.CalledProcessError) as reason:
        raise SystemExit(f"Publish this harness on main before scoring: {reason}")
    check = read(CHECK) if (ROOT/CHECK).exists() else {}
    if not (check.get("passed") and check.get("code") == sha(CODE)):
        raise SystemExit("Run `python -m round9.score verify` with this code first; it must pass")
    return manifest


# ---------------------------------------------------------------- run

def run_job(system, seed, map_path, identity):
    """Every drive of one system and seed. Prints progress, never an outcome."""
    torch.set_num_threads(THREADS)
    label = system if system == "P" else f"{system} seed {seed}"
    records = read(MANIFEST)["drives"]
    todo = [(k, r) for k, r in enumerate(records) if not saved(output(system, seed, k, r["parent"]), identity, r)]
    if todo:
        made = System(system, seed, City(map_path, vegas.read_map))
        output(system, seed, 0, "x").parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        for n, (k, record) in enumerate(todo, 1):
            d, lights, routes = load_drive(ingest.OUT/record["parent"], record, system in ("G", "P"))
            save_atomic(output(system, seed, k, record["parent"]), stamp=identity, system=system, seed=seed,
                        T=d["T"], S=d["S"], parent=d["parent"], **made.replay(d, lights, routes))
            if n % 10 == 0 or n == len(todo):
                print(f"{label}: {len(records) - len(todo) + n} of {len(records)} drives, "
                      f"{(time.perf_counter() - start)/60:.1f} min", flush=True)
    return label


def pooled(jobs, tasks):
    """Results of (function, *arguments) tasks run in separate processes; the first failure stops the rest."""
    with ProcessPoolExecutor(jobs) as pool:
        futures = {pool.submit(*task): n for n, task in enumerate(tasks)}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def run(map_path, jobs=4):
    gate(map_path)
    identity = stamp()
    OUT.mkdir(parents=True, exist_ok=True)
    with batch.exclusive(OUT/"run.lock"):
        for _, label in pooled(jobs, [(run_job, *job, map_path, identity) for job in RUNS]):
            print(label, "complete", flush=True)
    status()


def status():
    records = read(MANIFEST)["drives"]
    done = {job: sum(output(*job, k, r["parent"]).exists() for k, r in enumerate(records)) for job in RUNS}
    for (system, seed), n in done.items():
        print(f"{system if system == 'P' else f'{system} seed {seed}':11} {n:3d} of {len(records)} drives")
    print("Replays complete" if all(n == len(records) for n in done.values()) else "Replays not complete")


# ---------------------------------------------------------------- verify

def stored(name, system):
    """The stored seed 17 development replay of a system."""
    from experiments import round7_mpc, round8_mpc, v2_p3, v2_p5
    path = {"R0": lambda: round7_mpc.output(name, "R0", CHECK_SEED), "R1": lambda: round8_mpc.output(name, "H2", CHECK_SEED),
            "G": lambda: v2_p5.output(name, CHECK_SEED), "P": lambda: v2_p3.output(name, "pursuit")}[system]()
    with np.load(path) as z:
        return {k: z[k] for k in ("T", *METRICS)}


def agreement(new, old, share=SHARE):
    """Clip by clip agreement of a replay with its stored counterpart."""
    np.testing.assert_array_equal(new["T"], old["T"])
    gap = np.stack([np.abs(np.asarray(new[k], float) - np.asarray(old[k], float)) for k in METRICS])
    means = {k: float(np.mean(new[k]) - np.mean(old[k])) for k in METRICS}
    close = float((gap <= CLOSE).all(0).mean())
    return dict(clips=gap.shape[1], exact=float((gap == 0).all(0).mean()), close=close, largest_gap=float(gap.max()),
                mean_differences=means, passed=close >= share and max(map(abs, means.values())) <= MEAN)


def development(name, map_path):
    v2_data.check_map(map_path, v2_data.city(name))
    d = v2_data.load(name)
    return City(map_path, hdmap.read_map), d, Lights.load(v2_data.signals(name), d), v2_data.read_routes(name, d)


def whole(name, map_path, system):
    """A development set replayed in one batch, as its stored replay was."""
    torch.set_num_threads(THREADS)
    city, d, lights, routes = development(name, map_path)
    return agreement(dict(System(system, CHECK_SEED, city).replay(d, lights, routes), T=d["T"]), stored(name, system))


def as_drives(d, signals, routes, folder):
    """Write a set in the ingest's per-drive layout and return its manifest records."""
    with np.load(signals) as z:
        s = {k: z[k] for k in z.files}
    counts = np.diff(d["offsets"]).reshape(-1, FRAMES)
    records = []
    for parent in dict.fromkeys(d["parent"].tolist()):
        rows = np.flatnonzero(d["parent"] == parent)
        local = np.full(len(d["T"]), -1)
        local[rows] = np.arange(len(rows))
        keep = local[s["episode"]] >= 0
        blocks = [routes[i] for i in rows]
        payload = dict(
            replay=dict(T=d["T"][rows], S=d["S"][rows], parent=d["parent"][rows], poses=d["poses"][rows],
                        times=d["times"][rows], on_map=np.ones(len(rows), bool),
                        boxes=np.concatenate([d["boxes"][d["offsets"][i*FRAMES]:d["offsets"][(i + 1)*FRAMES]] for i in rows]),
                        offsets=np.r_[0, np.cumsum(counts[rows])]),
            signals=dict(T=d["T"][rows], times=s["times"][rows], episode=local[s["episode"][keep]],
                         **{k: s[k][keep] for k in ("frame", "connector", "status")}),
            routes=dict(T=d["T"][rows], roadblocks=np.array([b for r in blocks for b in r], np.int64),
                        offsets=np.r_[0, np.cumsum([len(r) for r in blocks])], covered=np.zeros(len(rows))))
        (folder/parent).mkdir()
        hashes = {}
        for key, values in payload.items():
            np.savez(folder/parent/f"{key}.npz", **values)
            hashes[key] = ingest.digest(folder/parent/f"{key}.npz")
        records.append(dict(parent=parent, clips=len(rows), hashes=hashes))
    return records


def by_drive(name, map_path, system):
    """The same set replayed drive by drive from the ingest's layout. G draws its samples from keys that
    hold the clip's place in its drive, so only the first drive can match the stored replay; for the other
    drives its inputs are compared instead."""
    torch.set_num_threads(THREADS)
    city, d, lights, routes = development(name, map_path)
    old, made, parts, same = stored(name, system), System(system, CHECK_SEED, city), [], True
    with TemporaryDirectory() as folder:
        for n, record in enumerate(as_drives(d, v2_data.signals(name), routes, Path(folder))):
            one, one_lights, one_routes = load_drive(Path(folder)/record["parent"], record)
            if system == "G":
                same &= same_tokens(city, d, lights, routes, one, one_lights, one_routes)
            if system != "G" or n == 0:
                parts.append(dict(made.replay(one, one_lights, one_routes), T=one["T"]))
    new = {k: np.concatenate([p[k] for p in parts]) for k in ("T", *METRICS)}
    n = len(new["T"])
    result = agreement(new, {k: v[:n] for k, v in old.items()}, SHARE_FIRST if system == "G" else SHARE)
    if system == "G":
        result.update(same_inputs=bool(same), passed=result["passed"] and bool(same))
    return result


def same_tokens(city, d, lights, routes, one, one_lights, one_routes, ticks=(0, 15, 30)):
    """Whether a drive gives G's model the tokens its clips have in the whole set."""
    rows = np.flatnonzero(np.isin(d["T"], one["T"]))
    for tick in ticks:
        a, b = subset(logged_context(d, tick), rows), logged_context(one, tick)
        pairs = [(scene_tokens(a, K), scene_tokens(b, K)),
                 (map_tokens(a, city.index, Rows(lights, rows), [routes[r] for r in rows], M),
                  map_tokens(b, city.index, one_lights, one_routes, M))]
        if not all(np.array_equal(getattr(x, k), getattr(y, k)) for x, y in pairs for k in x.__dataclass_fields__):
            return False
    return True


def invented(city, n=25):
    """Clips made up on the map: an ego and three vehicles that follow a lane at constant speed, with a
    red or a green light on every connector of the path. No log is read."""
    rng = np.random.default_rng(0)
    lines = city.layers[0]
    keys = rng.choice(sorted(k for k, line in lines.items() if k > 0 and length(line) >= 60), n, replace=False)
    times = np.tile(np.r_[-2., -1.5, -1., -.5, np.arange(FRAMES - 4)*.1], (n, 1))
    speeds = np.resize([0., .4, 3., 8., 14.], n)
    poses, boxes, counts, signals, routes = [], [], [], [], []
    for i, key in enumerate(keys):
        line = lines[key]
        path = centerline(city.road, np.r_[line[0], np.arctan2(*(line[1] - line[0])[::-1])])
        s = 35 + speeds[i]*times[i]
        xy, heading = path.at(s)
        poses.append(np.column_stack([xy, heading]))
        routes.append(route_ahead(poses[-1][4:], city.index, city.road.groups, lines, city.layers[3])[0])
        others = []
        for vehicle, (ahead, left, faster) in enumerate(((14., 0., -1.), (-12., 0., 0.), (6., 3.5, 2.))):
            where, yaw = path.at(s + ahead + max(faster, -speeds[i])*times[i])
            side = np.column_stack([-np.sin(yaw), np.cos(yaw)])*left
            others.append(np.column_stack([np.full(FRAMES, vehicle + 1.), where + side, yaw,
                                           np.full(FRAMES, 4.6), np.full(FRAMES, 1.9)]))
        boxes.append(np.stack(others, 1).reshape(-1, 6))
        counts.append(np.full(FRAMES, len(others)))
        signals += [(i, h, -k, ("red", "green")[i % 2]) for k in dict.fromkeys(path.keys.tolist()) if k < 0
                    for h in range(16)]
    d = dict(poses=np.stack(poses), times=times, boxes=np.concatenate(boxes),
             offsets=np.r_[0, np.cumsum(np.concatenate(counts))], T=np.array([f"invented{i}" for i in range(n)]),
             parent=np.full(n, "invented"))
    return d, Lights(*zip(*signals)), routes


def drives_vegas(map_path):
    """Every system on invented clips of the Las Vegas map. Only completion is recorded."""
    torch.set_num_threads(THREADS)
    city = City(map_path, vegas.read_map)
    d, lights, routes = invented(city)
    clips = {}
    for system in PAIRS["C1"] + ("G", "P"):
        out = System(system, CHECK_SEED, city).replay(d, lights, routes)
        clips[system] = int(np.isfinite(out["trace"]).all((1, 2)).sum())
    return dict(clips=clips, routes=sum(map(bool, routes)), passed=set(clips.values()) == {len(d["T"])})


def verify(boston, singapore, vegas_map, jobs=4):
    locked("check", vegas_map)
    runtime = lock.runtime()
    old = read(CHECK) if (ROOT/CHECK).exists() else {}
    if old.get("passed") and (old["code"], old["runtime"]) == (sha(CODE), runtime):
        print(CHECK, "| already passed with this code and environment")
        return
    maps = {"boston": Path(boston), "singapore": Path(singapore)}
    tasks = {f"{name} whole {system}": (whole, name, maps[name], system)
             for name in ("singapore", "boston") for system in ("G", "P", "R1", "R0")}
    tasks.update({f"boston by drive {system}": (by_drive, "boston", maps["boston"], system)
                  for system in ("P", "R1", "R0", "G")})
    tasks["las vegas map, invented clips"] = drives_vegas, Path(vegas_map)
    names, results = list(tasks), {}
    for n, result in pooled(jobs, list(tasks.values())):
        results[names[n]] = result
        detail = (f"{result['close']:.2%} of {result['clips']} clips within {CLOSE}, {result['exact']:.2%} identical, "
                  f"largest gap {result['largest_gap']:.1e}" if "close" in result else f"clips {result['clips']}")
        print(f"{names[n]:32} {'pass' if result['passed'] else 'FAIL'}  {detail}", flush=True)
    passed = all(r["passed"] for r in results.values())
    record = dict(code=sha(CODE), passed=passed, seed=CHECK_SEED, runtime=runtime,
                  rule=dict(close=CLOSE, share=SHARE, share_first_drive=SHARE_FIRST, mean=MEAN),
                  results={k: results[k] for k in names})
    (ROOT/CHECK).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", CHECK, "| all checks", "passed" if passed else "FAILED")
    if not passed:
        raise SystemExit(1)


# ---------------------------------------------------------------- latency

def latency(map_path):
    gate(map_path)
    torch.set_num_threads(THREADS)
    city = City(map_path, vegas.read_map)
    records = read(MANIFEST)["drives"]
    ends = np.cumsum([r["clips"] for r in records])
    chosen = np.sort(np.random.default_rng(0).choice(ends[-1], harness.WARMUP + TIMED, replace=False))
    singles, lights, routes = [], [], []
    for k, record in enumerate(records):
        rows = chosen[(chosen < ends[k]) & (chosen >= ends[k] - record["clips"])] - (ends[k] - record["clips"])
        if len(rows):
            d, drive_lights, drive_routes = load_drive(ingest.OUT/record["parent"], record)
            singles += [harness.one(d, int(i)) for i in rows]
            lights += [harness.Shifted(drive_lights, int(i)) for i in rows]
            routes += [[drive_routes[i]] for i in rows]
    d = {k: np.concatenate([s[k] for s in singles]) for k in ("poses", "times", "boxes", "T", "parent")}
    d["offsets"] = np.r_[0, np.cumsum(np.concatenate([np.diff(s["offsets"]) for s in singles]))]
    made = {name: System(name, CHECK_SEED, city) for name in ("R1", "G", "P")}
    calls = {}
    for name, system in made.items():
        calls.update(harness.measure(d, range(len(singles)), {name: lambda i, single: system.planner(
            single, lights[i], routes[i])}, system.executor))
    v1 = made["R1"].v1
    size = lambda *nets: int(sum(p.numel() for net in nets for p in net.parameters()))
    protocol = read(lock.LOCK)["protocol"]
    record = dict(stamp=stamp(), clips=TIMED, warmup_clips=harness.WARMUP, seed=CHECK_SEED, threads=torch.get_num_threads(),
                  parameters=dict(R0_and_R1=size(v1.models[0].net, v1.models[1], v1.hard, v1.weighted),
                                  G_diffusion=size(made["G"].model), P=0),
                  draws=protocol["draws"], diffusion_steps=protocol["diffusion_steps"],
                  planning_ms={dict(R1="R0_and_R1").get(k, k): milliseconds([c["total"] for c in v]) for k, v in calls.items()})
    write_once("results/round9_latency.json", json.dumps(record, indent=2) + "\n", replace=True)
    print(json.dumps(record["planning_ms"], indent=2))


def milliseconds(seconds):
    ms = 1000*np.asarray(seconds)
    return dict(calls=len(ms), p50=round(float(np.percentile(ms, 50)), 2), p95=round(float(np.percentile(ms, 95)), 2),
                p99=round(float(np.percentile(ms, 99)), 2), mean=round(float(ms.mean()), 2))


# ---------------------------------------------------------------- report

def collect():
    """Every clip in registered order, with each system's metrics per seed and its run totals."""
    identity, records = stamp(), read(MANIFEST)["drives"]
    missing = [output(*job, k, r["parent"]) for job in RUNS for k, r in enumerate(records)
               if not saved(output(*job, k, r["parent"]), identity, r)]
    require(not missing, f"{len(missing)} replays are missing; run `python -m round9.score run` again")
    drives = [load_drive(ingest.OUT/r["parent"], r, False)[0] for r in records]
    d = {k: np.concatenate([x[k] for x in drives]) for k in ("T", "S", "parent", "poses", "times", "on_map")}
    runs, totals = {}, {}
    for system, seed in RUNS:
        parts = []
        for k, record in enumerate(records):
            with np.load(output(system, seed, k, record["parent"])) as z:
                parts.append({key: z[key] for key in z.files if key != "trace"})
        for key in ("T", "S", "parent"):  # joined by anchor token, with scene and drive checked
            np.testing.assert_array_equal(np.concatenate([p[key] for p in parts]), d[key])
        values = {k: np.concatenate([p[k] for p in parts]).astype(float) for k in METRICS}
        side = np.concatenate([p["side"] for p in parts])
        values.update(contact_ahead=(side == 1).astype(float), contact_other=(side == 2).astype(float))
        require(all(np.isfinite(v).all() for v in values.values()), "Nonfinite metric")
        totals[system, seed] = {k: float(sum(p[k] for p in parts)) for k in
                                ("seconds", "plans", *(("no_lane", "all_zero", "emergency") if system == "P" else ("r0_plans",)))}
        for s in SEEDS if system == "P" else (seed,):
            runs[system, s] = values
    return d, runs, totals


def decide(rows):
    """The registered rules on the pooled rows of each comparison: criteria for the record, and verdicts."""
    criteria, verdicts = [], {}
    for name in ("C1", "C2", "C3"):
        if name in PRIMARY:
            pooled_rows, values = keyed(rows[name]), []
            for label, (cohort, metric, stat, sign, limit) in zip(("primary", "G1", "G2", "G3", "G4"),
                                                                 (PRIMARY[name], *GUARDS[name])):
                row = pooled_rows.get((cohort, metric))
                values.append((None if row is None else row[stat], 0 if row is None else row["drives"]))
                ok = row is not None and np.isfinite(row[stat]) and passes(row[stat], sign, limit)
                criteria.append([name, label, cohort, metric, stat, f"{sign} {limit:g}", values[-1][0], bool(ok)])
            verdicts[name] = verdict(name, values[0][0], [v for v, _ in values[1:]], min(n for _, n in values),
                                     verdicts.get("C1"))
        else:
            verdicts[name] = verdict(name, None, (), 0)
        criteria.append([name, "verdict", "", "", "", "", "", verdicts[name]])
    return criteria, verdicts


def table_text(head, rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(head)
    w.writerows([f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in rows)
    return out.getvalue()


def write_once(name, text, replace=False):
    path = ROOT/name
    if path.exists() and not replace and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{name} exists with other content; the verdict is applied once")
    path.write_text(text, encoding="utf-8", newline="\n")


def report():
    d, runs, totals = collect()
    g = cohorts(d)
    g["on_map"] = d["on_map"].astype(bool)
    rows = {name: calibrate.table(d, g, runs, WANTED, pair) for name, pair in PAIRS.items()}
    criteria, verdicts = decide(rows)
    systems = []
    for system in ("R0", "R1", "G", "P"):
        for cohort, metric in WANTED:
            if g[cohort].any():
                each = [float(runs[system, s][metric][g[cohort]].mean()) for s in SEEDS]
                systems.append([system, cohort, metric, int(g[cohort].sum()), len(set(d["parent"][g[cohort]])),
                                float(np.mean(each)), *each])
    head = ["comparison", "reference", "candidate", "seeds", "cohort", "metric", "clips", "drives", "reference_value",
            "candidate_value", "difference", "low", "high", "drives_lower", "drives_tied", "drives_higher"]
    write_once("results/round9_scores.csv", table_text(head, [
        [name, *PAIRS[name], r[0].replace(" ", "_"), *r[1:5], *map(float, r[5:10]), *r[10:]]
        for name in PAIRS for r in rows[name]]))
    write_once("results/round9_systems.csv", table_text(
        ["system", "cohort", "metric", "clips", "drives", "pooled", *(f"seed_{s}" for s in SEEDS)], systems))
    write_once("results/round9_decision.csv", table_text(
        ["comparison", "criterion", "cohort", "metric", "statistic", "rule", "value", "passed"], criteria))
    shares = {f"{s}_{seed}" if s != "P" else s: {k: (v if k in ("seconds", "plans") else v/t["plans"]) for k, v in t.items()}
              for (s, seed), t in totals.items()}
    write_once("results/round9_run.json", json.dumps(dict(
        stamp=stamp(), clips=len(d["T"]), drives=len(set(d["parent"])), verdicts=verdicts,
        shares_of_plans="r0_plans, no_lane, all_zero and emergency are shares of the planning calls", runs=shares),
        indent=2) + "\n")
    print(f"{len(d['T'])} clips, {len(set(d['parent']))} drives; cohorts",
          {k: int(m.sum()) for k, m in g.items()})
    for row in systems:
        print("{:3} {:8} {:14} {:6d} {:4d}  pooled {:9.4f}  seeds {:9.4f} {:9.4f} {:9.4f}".format(*row))
    for name, pair in PAIRS.items():
        print(f"\n{name}: {pair[1]} minus {pair[0]}")
        for r in rows[name]:
            if r[0] == "all seeds":
                print(f"  {r[1]:8} {r[2]:14} {r[7]:+.4f} [{r[8]:+.4f}, {r[9]:+.4f}]")
    print()
    for name, label, cohort, metric, stat, rule, value, ok in criteria:
        print(f"Verdict {name}: {ok}" if label == "verdict" else
              f"{name} {label:8} {cohort:5} {metric:14} {stat:10} {rule:9} {value if value is None else round(value, 4)}  "
              f"{'pass' if ok else 'FAIL'}")


def main(argv):
    command, rest = argv[0] if argv else "", argv[1:]
    if command == "verify" and len(rest) in (3, 4):
        verify(*rest[:3], *map(int, rest[3:]))
    elif command == "run" and len(rest) in (1, 2):
        run(Path(rest[0]), *map(int, rest[1:]))
    elif command == "latency" and len(rest) == 1:
        latency(Path(rest[0]))
    elif command in ("status", "report") and not rest:
        dict(status=status, report=report)[command]()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
