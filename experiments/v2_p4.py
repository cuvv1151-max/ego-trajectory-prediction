"""P4: hard samples, mined from G's replays on the training pool (docs/v2_dev.md, "P4 plan").

    python -m experiments.v2_p4 mine BOSTON_MAP PITTSBURGH_MAP [JOBS]
    python -m experiments.v2_p4 hard
    python -m experiments.v2_p4 train MODEL SEED
    python -m experiments.v2_p4 dev MAP SET [JOBS]
    python -m experiments.v2_p4 report SET
    python -m experiments.v2_p4 choose

mine: closed-loop replays of G (lazy: R0's planner below 2/3 m/s, the medoid of sixteen diffusion
samples above, H2) for seeds 17, 37 and 73 on the six training parts train0-2 and pit0-2.

hard: each seed's hard clips from its own replays (contacts, false departures, large errors);
writes artifacts/v2/p4_hard_SEED.npz and results/v2_p4_hard.json.

train (on the GPU server): D_route retrained as G's models were, except that every training
sample of a hard clip is drawn k times: MODEL W2 (k = 2) or W4 (k = 4). Writes
artifacts/v2/p4_MODEL_SEED.pt, never overwriting, and results/v2_p4_train_MODEL_SEED.json.

dev: each candidate planned exactly as G is, on a development SET (boston or singapore).

report: the round 8 rows of each candidate against R1 and against G (lazy G's P5b replays);
writes results/v2_p4_closed_SET.csv.

choose: the P4 rule; writes results/v2_p4_selection.json.
"""
import csv
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments.v2_data import DEVELOPMENT, FOLDER, REPO, check_map, city, load, read_routes, signals
from experiments.v2_p2_dev import MARGINS, model_path as p2_model_path, qualifies, r0_planner
from experiments.v2_train import SEEDS

REPLAYS = FOLDER/"replays"
RESULTS = REPO/"results"
PARTS = ("train0", "train1", "train2", "pit0", "pit1", "pit2")  # the training parts of recipe A3
CANDIDATES = dict(W2=2, W4=4)  # how many times each training sample of a hard clip is drawn
LARGE = .9  # a large error is at or above this quantile of the seed's mined mean errors
MARGIN = .005  # a candidate replaces G only if its two-city mean error is this much lower
SELECTION = RESULTS/"v2_p4_selection.json"
HARD = RESULTS/"v2_p4_hard.json"
G = "G"


def mine_output(part, seed):
    return REPLAYS/f"p4_mine_{part}_{seed}.npz"


def hard_path(seed):
    return FOLDER/f"p4_hard_{seed}.npz"


def model_path(name, seed):
    return p2_model_path("D_route", seed) if name == G else FOLDER/f"p4_{name}_{seed}.pt"


def output(name, candidate, seed):
    return REPLAYS/f"p4_{candidate}_{seed}_HL_H2_{name}.npz"


def shown(path):
    path = Path(path)
    return path.relative_to(REPO) if path.is_relative_to(REPO) else path


def digest(values):
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


# ---------------------------------------------------------------- replays

def r0_for(seed, map_path, d, check=True):
    """R0's planner as R1 replays it. check=False skips the test that its gate's drives are not
    the set's: that test guards development results, and mining runs on training drives."""
    if check:
        return r0_planner(seed, map_path, d)
    from experiments.round65_calibrate import policy
    p = policy(seed, map_path, "calibrated")
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    return p


def replay(map_path, name, jobs, check=True, threads=None):
    """Lazy-G replays with H2 on set name; jobs are (model file, seed, output path)."""
    import torch
    from experiments.round7_mpc import METRICS
    from experiments.round8_mpc import CONFIG
    from experiments.v2_dev_replay import index_for
    from src.datasets.scene_context import Lights
    from src.evaluation.replay import groups, stats
    from src.models import mpc, mpc_hold
    from src.simulation.runner_v2 import V1Policy, run_v2
    from src.simulation.v2_lazy import LazyHybrid
    from src.simulation.v2_policy import load_model
    if threads:
        torch.set_num_threads(threads)
    d = load(name)
    layers, index = index_for(map_path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    hold = groups(d)["hold"]
    for path, seed, out in jobs:
        model, saved = load_model(path)
        assert (saved["seed"], saved["variant"], saved["head"]) == (seed, "route", "diffusion")
        planner = LazyHybrid(V1Policy(r0_for(seed, map_path, d, check)), model, index, lights, routes, seed=seed)
        executor = mpc_hold.make("H2", area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        start = time.time()
        trace = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        seconds = time.time() - start
        values = stats(trace, d, rings)
        np.savez(out, model=Path(path).name, seed=seed, mode="HL", samples=16, executor="H2", set=name,
                 model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), T=d["T"], parent=d["parent"],
                 hold=hold, seconds=seconds, **{key: values[key] for key in METRICS})
        print(f"{name} {Path(path).stem} H2: mean error {values['mean_error'].mean():.4f}, overlap "
              f"{values['overlap'].mean():.4f}, off map {values['off_map'].mean():.4f} ({seconds:.0f} s)", flush=True)


def run_jobs(work, jobs):
    """work: (map, set, [(model file, seed, output)], check) tuples, run JOBS at a time."""
    if jobs <= 1:
        for item in work:
            replay(*item[:3], check=item[3])
        return
    threads = max(1, (os.cpu_count() or 1)//jobs)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(replay, *item[:3], item[3], threads) for item in work]):
            future.result()


def mine(boston_map, pittsburgh_map, jobs=1):
    maps = dict(boston=Path(boston_map), pittsburgh=Path(pittsburgh_map))
    for place, path in maps.items():
        check_map(path, place)
    work = [(maps[city(part)], part, [(model_path(G, seed), seed, mine_output(part, seed))], False)
            for part in PARTS for seed in SEEDS if not mine_output(part, seed).exists()]
    if not work:
        print("mining already complete", flush=True)
        return
    REPLAYS.mkdir(parents=True, exist_ok=True)
    run_jobs(work, jobs)


def dev(map_path, name, jobs=1):
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    check_map(map_path, city(name))
    missing = [model_path(c, s).name for c in CANDIDATES for s in SEEDS if not model_path(c, s).exists()]
    if missing:
        raise SystemExit(f"Missing models: {', '.join(missing)}")
    work = [(map_path, name, [(model_path(c, s), s, output(name, c, s))], True)
            for c in CANDIDATES for s in SEEDS if not output(name, c, s).exists()]
    if not work:
        print(name, "already complete", flush=True)
        return
    REPLAYS.mkdir(parents=True, exist_ok=True)
    run_jobs(work, jobs)


# ---------------------------------------------------------------- hard clips

def hard():
    """Each seed's hard clips: an overlap, a false departure from a hold, or a mean error at or
    above the seed's LARGE quantile over the six parts."""
    summary = dict(rule="docs/v2_dev.md, P4 plan", parts=list(PARTS), large_quantile=LARGE, seeds={})
    for seed in SEEDS:
        runs = []
        for part in PARTS:
            path = mine_output(part, seed)
            if not path.exists():
                raise SystemExit(f"Missing {path.name}; run mine first")
            with np.load(path) as z:
                if hashlib.sha256(model_path(G, seed).read_bytes()).hexdigest() != str(z["model_sha256"]):
                    raise SystemExit(f"{path.name} was not replayed with G's model for seed {seed}")
                runs.append(dict(part=part, T=z["T"], overlap=z["overlap"] > 0, hold=z["hold"].astype(bool),
                                 moved=z["reaches_2m"] > 0, error=z["mean_error"].astype(float)))
        threshold = float(np.quantile(np.concatenate([r["error"] for r in runs]), LARGE))
        out = {k: [] for k in ("part", "clip", "contact", "departure", "large")}
        per_part = {}
        for r in runs:
            kinds = dict(contact=r["overlap"], departure=r["hold"] & r["moved"], large=r["error"] >= threshold)
            rows = np.flatnonzero(kinds["contact"] | kinds["departure"] | kinds["large"])
            out["part"] += [r["part"]]*len(rows)
            out["clip"] += rows.tolist()
            for k, v in kinds.items():
                out[k] += v[rows].tolist()
            per_part[r["part"]] = dict(clips=int(len(r["T"])), hard=int(len(rows)), T_sha256=digest(r["T"]),
                                       **{k: int(v.sum()) for k, v in kinds.items()})
        np.savez(hard_path(seed), seed=seed, threshold=threshold, part=np.array(out["part"]),
                 clip=np.array(out["clip"], int), **{k: np.array(out[k], bool) for k in ("contact", "departure", "large")},
                 parts=np.array(PARTS), T_sha256=np.array([per_part[p]["T_sha256"] for p in PARTS]))
        clips = sum(v["clips"] for v in per_part.values())
        summary["seeds"][str(seed)] = dict(large_error_threshold=round(threshold, 4), clips=clips,
                                           hard=len(out["clip"]), share=round(len(out["clip"])/clips, 4),
                                           **{k: int(np.sum(out[k])) for k in ("contact", "departure", "large")},
                                           parts=per_part)
        print(f"seed {seed}: {len(out['clip'])} hard clips of {clips} ({len(out['clip'])/clips:.1%}); contacts "
              f"{sum(out['contact'])}, false departures {sum(out['departure'])}, large errors {sum(out['large'])} "
              f"(mean error >= {threshold:.3f} m)", flush=True)
    HARD.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("wrote", shown(HARD), "and", ", ".join(hard_path(s).name for s in SEEDS))


def sample_clips(parts, folder=FOLDER):
    """(part, clip) of every training sample, in the order experiments.v2_p2_train.load_pool reads
    them, with each part's clip names."""
    names, clips, titles = [], [], {}
    for part in parts:
        with np.load(folder/f"samples_{part}.npz") as z:
            names += [part]*len(z["clip"])
            clips.append(z["clip"].astype(int))
            titles[part] = z["T"]
    return np.array(names), np.concatenate(clips), titles


def hard_rows(seed, parts, folder=FOLDER):
    """Whether each training sample belongs to one of the seed's hard clips."""
    names, clips, titles = sample_clips(parts, folder)
    with np.load(folder/f"p4_hard_{seed}.npz") as z:
        if tuple(z["parts"]) != tuple(parts):
            raise SystemExit(f"p4_hard_{seed}.npz was mined on other parts")
        for part, sha in zip(z["parts"], z["T_sha256"]):
            if digest(titles[str(part)]) != str(sha):
                raise SystemExit(f"p4_hard_{seed}.npz and samples_{part}.npz list different clips")
        chosen = set(zip(z["part"].tolist(), z["clip"].tolist()))
    return np.array([(n, int(c)) in chosen for n, c in zip(names.tolist(), clips)])


def reweighted(samples, mask, k):
    """The samples with every row in mask drawn k times in all: k - 1 copies appended."""
    extra = np.repeat(np.flatnonzero(mask), k - 1)
    return {key: np.concatenate([v, v[extra]]) for key, v in samples.items()}


# ---------------------------------------------------------------- training

def train(name, seed):
    import torch
    from experiments import v2_p2_train as p2
    from src.models.v2_diffusion import DiffusionPlanner
    seed = int(seed)
    if name not in CANDIDATES or seed not in SEEDS:
        raise SystemExit(f"MODEL must be one of {tuple(CANDIDATES)} and SEED one of {SEEDS}")
    out = model_path(name, seed)
    if out.exists():
        raise SystemExit(f"{out.name} exists; P4 models are never overwritten")
    if not hard_path(seed).exists():
        raise SystemExit(f"{hard_path(seed).name} is missing; run hard on the machine that mined, then copy it here")
    recipe = p2.recipe_for("D_route")
    train_parts, val_parts = p2.parts(recipe)
    if tuple(train_parts) != PARTS:
        raise SystemExit(f"Recipe {recipe} trains on {train_parts}, not on the mined parts")
    config = p2.DIFFUSION
    threads = min(8, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else f"CPU, {threads} threads"
    training, validation, table = p2.load_pool(recipe)
    mask = hard_rows(seed, train_parts)
    assert len(mask) == len(training["target"])
    k = CANDIDATES[name]
    weighted = reweighted(training, mask, k)
    print(f"{name} {seed} on recipe {recipe}: {len(training['target'])} training samples, {int(mask.sum())} of them "
          f"from hard clips, each drawn {k} times ({len(weighted['target'])} rows); {len(validation['target'])} "
          f"validation samples; {hardware}", flush=True)
    start = time.time()
    state, epoch, history = p2.fit(weighted, validation, table, "diffusion", "route", p2.RECIPES[recipe]["mirror"],
                                   seed, config, log=lambda line: print(line, flush=True), device=device)
    model = DiffusionPlanner(config["width"], config["layers"], config["heads"], config["dropout"],
                             config["denoiser_layers"])
    model.load_state_dict(state)
    errors = p2.plan_errors(model.to(device), "diffusion", validation, table, True, seed)
    hard_sha = hashlib.sha256(hard_path(seed).read_bytes()).hexdigest()
    torch.save(dict(state=state, config=config, head="diffusion", variant="route", recipe=recipe, seed=seed,
                    epoch=epoch, mirror=p2.RECIPES[recipe]["mirror"], segments_sha256=table.sha256, train=train_parts,
                    validation=val_parts, hard=dict(k=k, file=hard_path(seed).name, sha256=hard_sha,
                                                    samples=int(mask.sum()))), out)
    record = dict(model=name, k=k, head="diffusion", variant="route", recipe=recipe, seed=seed, hardware=hardware,
                  torch=torch.__version__, python=platform.python_version(),
                  parameters=int(sum(v.numel() for v in model.parameters())), best_epoch=epoch,
                  minutes=round((time.time() - start)/60, 1), train=list(train_parts), validation=list(val_parts),
                  samples=dict(train=len(training["target"]), hard=int(mask.sum()), rows=len(weighted["target"]),
                               validation=len(validation["target"])),
                  hard_file=dict(name=hard_path(seed).name, sha256=hard_sha), validation_plans=errors, config=config,
                  history=history)
    path = RESULTS/f"v2_p4_train_{name}_{seed}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("best epoch", epoch, "| validation plans", errors, "| wrote", shown(out), "and",
          shown(path), flush=True)


# ---------------------------------------------------------------- report and rule

def read(path, d):
    from experiments.round7_mpc import METRICS
    if not path.exists():
        raise SystemExit(f"Missing {path.name}; run dev first")
    with np.load(path) as z:
        np.testing.assert_array_equal(z["T"], d["T"])
        return {k: z[k].astype(float) for k in METRICS}


def report_path(name):
    return RESULTS/f"v2_p4_closed_{name}.csv"


def report(name):
    from experiments.round6_report import cohorts
    from experiments.round65_calibrate import table
    from experiments.round8_mpc import ROWS, output as round8
    from experiments.v2_p5 import output as lazy
    if name not in DEVELOPMENT:
        raise SystemExit(f"SET must be one of {DEVELOPMENT}")
    d = load(name)
    g = cohorts(d)
    runs = {}
    for seed in SEEDS:
        runs["R1", seed] = read(round8(name, "H2", seed), d)
        runs[G, seed] = read(lazy(name, seed), d)
        for c in CANDIDATES:
            runs[c, seed] = read(output(name, c, seed), d)
    rows = []
    for reference in ("R1", G):
        for c in CANDIDATES:
            rows += [[reference, c, *row] for row in table(d, g, runs, ROWS, (reference, c))]
    path = report_path(name)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "clips", "drives", "reference_value",
                    "candidate_value", "difference", "low", "high", "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([*row[:2], row[2].replace(" ", "_"), *row[3:7], *(f"{v:.6f}" for v in row[7:12]), *row[12:]]
                    for row in rows)
    for row in rows:
        if row[2] == "all seeds":
            print(*row[:2], *row[3:7], *(f"{v:+.4f}" if isinstance(v, float) else v for v in row[7:]), sep=" | ")
    print("wrote", shown(path))


def choose():
    """P4 rule: the candidates within R1's P2 margins in both cities; the one with the lowest
    two-city mean error replaces G only if that error is more than MARGIN below G's."""
    tables = {}
    for name in DEVELOPMENT:
        path = report_path(name)
        if not path.exists():
            raise SystemExit(f"Missing {path.name}; run report {name} first")
        with path.open(encoding="utf-8") as f:
            tables[name] = [r for r in csv.DictReader(f) if r["seeds"] == "all_seeds"]

    def rows(name, reference, candidate):
        return {(r["cohort"], r["metric"]): r for r in tables[name]
                if r["reference"] == reference and r["candidate"] == candidate}
    candidates, qualifying = {}, []
    g_errors = {n: float(rows(n, G, next(iter(CANDIDATES)))["all", "mean_error"]["reference_value"]) for n in DEVELOPMENT}
    g_mean = float(np.mean(list(g_errors.values())))
    for c in CANDIDATES:
        checks = {n: qualifies(rows(n, "R1", c)) for n in DEVELOPMENT}
        errors = {n: float(rows(n, "R1", c)["all", "mean_error"]["candidate_value"]) for n in DEVELOPMENT}
        against_g = {n: {k: float(rows(n, G, c)[key][k]) for key, k in
                         ((("all", "mean_error"), "difference"), (("all", "mean_error"), "low"),
                          (("all", "mean_error"), "high"))} for n in DEVELOPMENT}
        candidates[c] = dict(k=CANDIDATES[c], checks=checks, mean_error=errors,
                             two_city_mean=float(np.mean(list(errors.values()))), mean_error_against_G=against_g)
        if all(all(v.values()) for v in checks.values()):
            qualifying.append(c)
    best = min(qualifying, key=lambda c: candidates[c]["two_city_mean"]) if qualifying else None
    replaces = best is not None and candidates[best]["two_city_mean"] < g_mean - MARGIN
    record = dict(rule=f"docs/v2_dev.md, P4 plan: within R1's P2 margins ({MARGINS}) in both cities; the lowest "
                       f"two-city mean error replaces G only if more than {MARGIN} m below G's",
                  G=dict(mean_error=g_errors, two_city_mean=g_mean), candidates=candidates, qualifying=qualifying,
                  best=best, chosen=best if replaces else G,
                  decision=f"{best} replaces G" if replaces else "G stays")
    if SELECTION.exists() and json.loads(SELECTION.read_text(encoding="utf-8"))["chosen"] != record["chosen"]:
        raise SystemExit(f"{SELECTION.name} exists with another choice")
    SELECTION.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "mine":
        mine(rest[0], rest[1], int(rest[2]) if len(rest) > 2 else 1)
    elif command == "hard":
        hard()
    elif command == "train":
        train(*rest)
    elif command == "dev":
        dev(Path(rest[0]), rest[1], int(rest[2]) if len(rest) > 2 else 1)
    elif command == "report":
        report(rest[0])
    elif command == "choose":
        choose()
    else:
        raise SystemExit(__doc__)
