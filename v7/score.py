"""Replays and verdicts of V7 (v7/plan.md).

    python -m v7.score check MAP         # some minutes, before the download: two used drives must repeat round 9
    python -m v7.score run MAP [JOBS]    # replays the new drives; a stopped run continues where it stopped
    python -m v7.score status            # counts finished replays; reads no outcome
    python -m v7.score report            # applies the rules once; writes results/v7_*.csv and v7_run.json
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from experiments import round65_calibrate as calibrate
from experiments.evaluate_temporal import paired
from experiments.history55 import SEEDS
from experiments.round6 import save_atomic
from experiments.round6_report import cohorts
from experiments.round7_confirm import keyed, passes
from experiments.round7_mpc import METRICS
from round9 import score as old
from round9.score import City, System
from tools import round9_batch as batch, round9_ingest as ingest, round9_lock as lock, round9_map as vegas
from tools.round9_split import ROOT, read, require, sha
from v7 import drives, freeze
from v7.loop import MODES, replay

RUNS = ROOT/"artifacts/v7/runs"
THREADS = 2  # per process, as in round 9
MAIN = ("recorded", "reacting")
EVERY = tuple(MODES)
# (system, seed, mode), the longest first. The diffusion planner skips the two other kinds of drivers.
JOBS = (*(("G", s, m) for m in MAIN for s in SEEDS), *(("P", 0, m) for m in EVERY),
        *(("R1", s, m) for m in EVERY for s in SEEDS), *(("R0", s, m) for m in EVERY for s in SEEDS))
COST = dict(G=51, P=29, R1=22, R0=3)  # seconds per drive in round 9, only for the time still needed
CHECKED = 2  # used drives that must give round 9's stored results before anything new is downloaded
SYSTEMS = ("R0", "R1", "G", "P")
WANTED = old.WANTED
FIELDS = (*METRICS, "contact_ahead", "contact_other")

# C1: guardrails of round 9, now among reacting vehicles. (cohort, metric, statistic, sign, limit)
C1 = (("primary", "all", "overlap", "high", "<", 0.), ("G1", "hold", "reaches_2m", "high", "<=", .015),
      ("G2", "all", "off_map", "difference", "<=", .005), ("G3", "all", "mean_error", "difference", "<=", .05),
      ("G4", "near", "reaches_2m", "difference", ">=", -.02))
# C2: P against R1. The ranking turns round if both hold.
C2 = (("recorded", "high", "<", 0.), ("reacting", "low", ">", 0.))
# C3: R1's overlap among recorded vehicles minus twice that among reacting ones.
C3 = ("low", ">", 0.)


def rules():
    """The numbers above, for the freeze."""
    return dict(C1=C1, C2=C2, C3=C3, order=["C1", "C2", "C3"], seeds=list(SEEDS), threads=THREADS, check=CHECKED,
                jobs=JOBS)


def output(system, seed, mode, k, parent):
    return RUNS/mode/(system if system == "P" else f"{system}_{seed}")/f"{k+1:03d}_{parent}.npz"


def stamp():
    return sha(drives.MANIFEST)


def finished(path, key, record):
    if not path.exists():
        return False
    with np.load(path) as z:
        require(z["stamp"].item() == key and len(z["T"]) == record["clips"], f"{path.name} belongs to another run")
    return True


def usable():
    """The prepared drives that have at least one clip."""
    return [r for r in read(drives.MANIFEST)["drives"] if r["clips"]]


# ---------------------------------------------------------------- check

def repeat(name, map_path):
    """One system on used drives. Without reactions it must give what round 9 stored; with them it must run."""
    torch.set_num_threads(THREADS)
    seed = 0 if name == "P" else SEEDS[0]
    made, new, stored = System(name, seed, City(map_path, vegas.read_map)), [], []
    for k, record in enumerate(read(old.MANIFEST)["drives"][:CHECKED]):
        d, lights, routes = old.load_drive(ingest.OUT/record["parent"], record)
        out = replay(made, d, lights, routes, "recorded")
        new.append({"T": d["T"], **{m: out[m] for m in METRICS}})
        with np.load(old.output(name, seed, k, record["parent"])) as z:
            stored.append({m: z[m] for m in ("T", *METRICS)})
        for mode in EVERY[1:] if k == 0 else ():
            replay(made, d, lights, routes, mode)
    return old.agreement(*({m: np.concatenate([x[m] for x in xs]) for m in ("T", *METRICS)} for xs in (new, stored)))


def check(map_path):
    key, path = freeze.gate(map_path), ROOT/freeze.CHECK
    if path.exists() and read(freeze.CHECK) == dict(read(freeze.CHECK), freeze=key, passed=True):
        print("Already passed with this freeze")
        return
    tip = freeze.public()
    print("Repeating two drives of round 9, some minutes", flush=True)
    results = {}
    for k, result in old.pooled(len(SYSTEMS), [(repeat, name, map_path) for name in SYSTEMS]):
        results[SYSTEMS[k]] = result
        print(f"  {SYSTEMS[k]}: {result['exact']:.1%} of {result['clips']} clips identical, {result['close']:.1%} within "
              f"{old.CLOSE:g}: {'pass' if result['passed'] else 'FAIL'}", flush=True)
    passed = all(r["passed"] for r in results.values())
    record = dict(freeze=key, main=tip, passed=passed, runtime=lock.runtime(), results={k: results[k] for k in SYSTEMS})
    path.write_text(json.dumps(record, indent=1)+"\n", encoding="utf-8", newline="\n")
    require(passed, "The replays do not repeat round 9")


# ---------------------------------------------------------------- run

def run_job(system, seed, mode, map_path, key):
    """Every drive of one system and seed in one kind of traffic. Prints progress, never an outcome."""
    torch.set_num_threads(THREADS)
    drives.stay_awake()
    todo = [(k, r) for k, r in enumerate(usable()) if not finished(output(system, seed, mode, k, r["parent"]), key, r)]
    if todo:
        made = System(system, seed, City(map_path, vegas.read_map))
        output(system, seed, mode, 0, "x").parent.mkdir(parents=True, exist_ok=True)
        for k, record in todo:
            d, lights, routes = old.load_drive(drives.OUT/record["parent"], record)
            save_atomic(output(system, seed, mode, k, record["parent"]), stamp=key, mode=mode, system=system, seed=seed,
                        T=d["T"], S=d["S"], parent=d["parent"], **replay(made, d, lights, routes, mode))
    return f"{system if system == 'P' else f'{system} seed {seed}'}, {mode}"


def watch(over, every=300):
    """Prints every five minutes how far the replays are."""
    names = [r["parent"] for r in usable()]
    parts = [(COST[system], output(system, seed, mode, k, n)) for system, seed, mode in JOBS for k, n in enumerate(names)]
    done = lambda: [c for c, path in parts if path.exists()]
    total, first, start = sum(c for c, _ in parts), sum(done()), time.time()
    while not over.wait(every):
        now = done()
        left = f"about {(time.time()-start)/60*(total-sum(now))/(sum(now)-first):.0f} min to go" if sum(now) > first else "starting"
        print(f"{time.strftime('%H:%M')}  {len(now)} of {len(parts)} drive replays, {left}", flush=True)


def run(map_path, jobs=6):
    key = freeze.ready(map_path)
    manifest = read(drives.MANIFEST)
    require(manifest["freeze"] == key, "The drives were prepared under another freeze")
    require([r["parent"] for r in manifest["drives"]] == drives.chosen(), "Unexpected drives")
    drives.stay_awake()
    RUNS.mkdir(parents=True, exist_ok=True)
    with batch.exclusive(RUNS/"run.lock"):
        print(f"Replaying {len(usable())} drives in {len(JOBS)} parts, {jobs} at a time", flush=True)
        over = threading.Event()
        threading.Thread(target=watch, args=(over,), daemon=True).start()
        try:
            for n, (_, label) in enumerate(old.pooled(jobs, [(run_job, *job, map_path, stamp()) for job in JOBS]), 1):
                print(f"{time.strftime('%H:%M')}  part {n} of {len(JOBS)} done: {label}", flush=True)
        finally:
            over.set()
    status()


def status():
    records, missing = usable(), 0
    for mode in EVERY:
        done = {}
        for system, seed, m in JOBS:
            if m == mode:
                n = sum(output(system, seed, m, k, r["parent"]).exists() for k, r in enumerate(records))
                missing += len(records)-n
                done[system if system == "P" else f"{system}_{seed}"] = n
        print(f"{mode:9}", ", ".join(f"{k} {n}" for k, n in done.items()), f"of {len(records)} drives")
    print("Replays complete" if not missing else f"{missing} replays to go")


# ---------------------------------------------------------------- report

def collect():
    """Every clip in order, and each run's metrics per clip. P's one run stands for each seed."""
    records, key = usable(), stamp()
    parts = [old.load_drive(drives.OUT/r["parent"], r, False)[0] for r in records]
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("T", "S", "parent", "poses", "times", "on_map")}
    values, extra = {}, {}
    for system, seed, mode in JOBS:
        got = []
        for k, record in enumerate(records):
            path = output(system, seed, mode, k, record["parent"])
            require(finished(path, key, record), f"Missing {mode}/{path.parent.name}/{path.name}; run `python -m v7.score run` again")
            with np.load(path) as z:
                got.append({f: z[f] for f in z.files if f != "trace"})
        np.testing.assert_array_equal(np.concatenate([g["T"] for g in got]), d["T"])
        one = {f: np.concatenate([g[f] for g in got]).astype(float) for f in (*METRICS, "side", "reacted", "lag", "braking")}
        one.update(contact_ahead=(one["side"] == 1).astype(float), contact_other=(one["side"] == 2).astype(float))
        require(all(np.isfinite(v).all() for v in one.values()), "Nonfinite metric")
        for s in SEEDS if system == "P" else (seed,):
            values[mode, system, s] = one
        extra[mode, system, seed] = {f: float(sum(g[f] for g in got)) for f in ("seconds", "plans")}
    return d, values, extra


def compare(d, g, values, a, b, wanted):
    """Rows of round 9's table: b minus a, where a and b are (mode, system)."""
    runs = {(name, s): values[(*pair, s)] for name, pair in (("a", a), ("b", b)) for s in SEEDS}
    return calibrate.table(d, g, runs, wanted, ("a", "b"))


def pooled(values, mode, system, metric):
    return np.mean([values[mode, system, s][metric] for s in SEEDS], 0)


def interval(diff, parent):
    mean, low, high, _ = paired(diff, parent)
    return dict(difference=float(mean), low=float(low), high=float(high))


def verdicts(d, g, values):
    """The registered rules: criteria for the record, and one word per claim."""
    criteria, words = [], {}
    rows = keyed(compare(d, g, values, ("reacting", "R0"), ("reacting", "R1"), WANTED))
    ok = {}
    for label, cohort, metric, stat, sign, limit in C1:
        row = rows.get((cohort, metric), {})
        value = row.get(stat)
        ok[label] = value is not None and row["drives"] >= 2 and bool(np.isfinite(value)) and bool(passes(value, sign, limit))
        criteria.append(["C1", label, cohort, metric, stat, f"{sign} {limit:g}", value, ok[label]])
    guards = all(v for k, v in ok.items() if k != "primary")
    words["C1"] = "rejected" if not guards else "confirmed" if ok["primary"] else "not confirmed"
    both = []
    for mode, stat, sign, limit in C2:
        value = interval(pooled(values, mode, "P", "overlap")-pooled(values, mode, "R1", "overlap"), d["parent"])[stat]
        both.append(value < limit if sign == "<" else value > limit)
        criteria.append(["C2", mode, "all", "overlap", stat, f"{sign} {limit:g}", value, both[-1]])
    stat, sign, limit = C3
    value = interval(pooled(values, "recorded", "R1", "overlap")-2*pooled(values, "reacting", "R1", "overlap"), d["parent"])[stat]
    criteria.append(["C3", "primary", "all", "overlap", stat, f"{sign} {limit:g}", value, value > limit])
    words["C2"] = ("confirmed" if all(both) else "not confirmed") if words["C1"] == "confirmed" else "descriptive"
    words["C3"] = ("confirmed" if value > limit else "not confirmed") if words["C2"] == "confirmed" else "descriptive"
    return criteria, words


def report():
    freeze.check()
    d, values, extra = collect()
    g = cohorts(d)
    g["on_map"] = d["on_map"].astype(bool)
    criteria, words = verdicts(d, g, values)
    overlap = (("all", "overlap"), ("all", "contact_ahead"), ("all", "contact_other"))
    pairs = [(f"{m}: R1 - R0", (m, "R0"), (m, "R1"), WANTED if m in MAIN else overlap) for m in EVERY]
    pairs += [(f"{m}: P - R1", (m, "R1"), (m, "P"), WANTED if m in MAIN else overlap) for m in EVERY]
    pairs += [(f"{m}: G - R1", (m, "R1"), (m, "G"), WANTED) for m in MAIN]
    pairs += [(f"{s}: reacting - recorded", ("recorded", s), ("reacting", s), WANTED) for s in SYSTEMS]
    scores = {name: compare(d, g, values, a, b, wanted) for name, a, b, wanted in pairs}
    systems = []
    for mode in EVERY:
        for system in SYSTEMS:
            if (mode, system, SEEDS[0]) in values:
                for cohort, metric in (w for w in WANTED if g[w[0]].any()):
                    each = [float(values[mode, system, s][metric][g[cohort]].mean()) for s in SEEDS]
                    systems.append([mode, system, cohort, metric, int(g[cohort].sum()), len(set(d["parent"][g[cohort]])),
                                    float(np.mean(each)), *each])
    old.write_once("results/v7_scores.csv", old.table_text(
        ["comparison", "seeds", "cohort", "metric", "clips", "drives", "first", "second", "difference", "low", "high",
         "drives_lower", "drives_tied", "drives_higher"],
        [[name, r[0].replace(" ", "_"), *r[1:5], *map(float, r[5:10]), *r[10:]] for name in scores for r in scores[name]]))
    old.write_once("results/v7_systems.csv", old.table_text(
        ["mode", "system", "cohort", "metric", "clips", "drives", "pooled", *(f"seed_{s}" for s in SEEDS)], systems))
    old.write_once("results/v7_decision.csv", old.table_text(
        ["claim", "criterion", "cohort", "metric", "statistic", "rule", "value", "passed"],
        criteria+[[c, "verdict", "", "", "", "", "", w] for c, w in words.items()]))
    others = {}
    for (mode, system, seed), v in values.items():
        if mode != "recorded" and (system != "P" or seed == SEEDS[0]):
            others[f"{mode} {system} {seed if system != 'P' else ''}".strip()] = dict(
                vehicles_reacting_per_clip=float(v["reacted"].mean()), clips_with_a_reaction=float((v["reacted"] > 0).mean()),
                clips_braking_over_4=float((v["braking"] > 4).mean()), median_lag_m=float(np.median(v["lag"][v["lag"] > 0])) if (v["lag"] > 0).any() else 0.)
    old.write_once("results/v7_run.json", json.dumps(dict(
        stamp=stamp(), clips=len(d["T"]), drives=len(set(d["parent"])), verdicts=words, other_vehicles=others,
        runs={" ".join(map(str, k)): v for k, v in extra.items()}), indent=1)+"\n")
    show(d, g, systems, scores, criteria, words)


def show(d, g, systems, scores, criteria, words):
    print(f"{len(d['T'])} clips, {len(set(d['parent']))} drives;", ", ".join(f"{k} {int(m.sum())}" for k, m in g.items()))
    level = {(m, s, c, k): v for m, s, c, k, _, _, v, *_ in systems}
    print("\nOverlap, %            " + "".join(f"{s:>8}" for s in SYSTEMS))
    for mode in EVERY:
        print(f"  {mode:20}" + "".join(f"{100*level[mode, s, 'all', 'overlap']:8.2f}" if (mode, s, "all", "overlap") in level else "       -" for s in SYSTEMS))
    print()
    for name, rows in scores.items():
        for r in rows:
            if r[0] == "all seeds" and r[2] in ("overlap", "contact_ahead", "contact_other", "off_map", "mean_error") and r[1] == "all":
                scale, unit = (1, "m ") if r[2] == "mean_error" else (100, "pp")
                print(f"{name:28} {r[2]:14} {scale*r[7]:+7.3f} {unit} [{scale*r[8]:+.3f}, {scale*r[9]:+.3f}]")
    print()
    for claim, label, cohort, metric, stat, rule, value, ok in criteria:
        print(f"{claim} {label:8} {cohort:5} {metric:11} {stat:10} {rule:9} {'none' if value is None else f'{value:+.4f}'}  {'pass' if ok else 'FAIL'}")
    print("; ".join(f"{c}: {w}" for c, w in words.items()))


def main(argv):
    command, rest = argv[0] if argv else "", argv[1:]
    if command == "run" and len(rest) in (1, 2):
        run(Path(rest[0]), *map(int, rest[1:]))
    elif command == "check" and len(rest) == 1:
        check(Path(rest[0]))
    elif command in ("status", "report") and not rest:
        dict(status=status, report=report)[command]()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
