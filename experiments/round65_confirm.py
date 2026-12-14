"""Round 6.5 confirmation on the sealed Singapore holdout (docs/round65_plan.md).

    python -m experiments.round65_confirm select
    python -m experiments.round65_confirm lock MAP
    python -m experiments.round65_confirm status MAP
    python -m experiments.round65_confirm eval MAP SEED
    python -m experiments.round65_confirm report

`select` applies the plan's selection rule to the development tables and writes
results/round65_selection.json. `lock` fingerprints the plan, the selection, the split, the
models, the map, the code and the runtime, and its public copy unseals the holdout for
`round65_prepare holdout`. Replays refuse on any mismatch, replay every holdout clip and never
overwrite. `report` applies the pre-registered criteria once.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS, METRICS, digest
from experiments.round6 import (THREADS, sha256, text_hash, environment, differences, stamp,
                                save_atomic, name)
from experiments.round65_calibrate import cohorts_with_map, path as calibration, policy, table, write_table
from experiments.round65_prepare import LOCK as PUBLIC, folder, load_part, summary_path
from experiments.singapore_freeze import PUBLIC as FREEZE, LOCAL
from src.evaluation.replay import stats
from src.simulation.replay import run

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO/"results"
SELECTION = RESULTS/"round65_selection.json"
LOCK = LOCAL/"round65_lock.json"
TEXTS = ("docs/round65_plan.md", "results/round65_selection.json", "results/round65_split.json",
         "results/round65_development_ingest.json", "results/singapore_freeze.json")
PRIMARY = {"calibrated": ("all", "mean_error", "<", "high", 0.),
           "cue": ("near_no_lead", "reaches_2m", ">", "low", 0.)}
GUARDS = (("G1", "hold", "reaches_2m", "high", .015),
          ("G2", "all", "overlap", "difference", .005),
          ("G3", "all", "off_map", "difference", .005))
TABLES = {"calibrated": "round65_calibration_{}.csv", "cue": "round65_cue_{}.csv"}
CITIES = ("boston", "singapore")


def development(variant, city):
    with (RESULTS/TABLES[variant].format(city)).open(encoding="utf-8") as f:
        return {(r["cohort"], r["metric"]): r for r in csv.DictReader(f) if r["seeds"] == "all_seeds"}


def qualifies(rows, variant):
    """Plan rule: the primary outcome moves in the intended direction and every guardrail holds."""
    cohort, metric, sign, _, _ = PRIMARY[variant]
    diff = float(rows[cohort, metric]["difference"])
    checks = {"primary": diff < 0 if sign == "<" else diff > 0}
    for label, cohort, metric, stat, limit in GUARDS:
        checks[label] = float(rows[cohort, metric][stat]) <= limit
    return checks


def select():
    record = dict(plan="docs/round65_plan.md", rule="primary in the intended direction and all guardrails, "
                  "on Boston and Singapore development separately", variants=[], checks={})
    for variant in PRIMARY:
        checks = {city: qualifies(development(variant, city), variant) for city in CITIES}
        record["checks"][variant] = checks
        if all(all(c.values()) for c in checks.values()):
            record["variants"].append(variant)
    if SELECTION.exists() and json.loads(SELECTION.read_text(encoding="utf-8")) != record:
        raise SystemExit("A different selection is already recorded")
    SELECTION.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, sort_keys=True))


def selected():
    variants = json.loads(SELECTION.read_text(encoding="utf-8"))["variants"]
    if not variants:
        raise SystemExit("No variant qualified; there is no confirmation run")
    if variants != ["calibrated"]:
        raise SystemExit(f"Confirmation is implemented for fix A only, not {variants}")
    return ("switch", *variants)


def code_files():
    files = {Path(__file__).resolve()}
    for key, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if key != "__main__" and path and path.endswith(".py") and Path(path).is_absolute():
            full = Path(path).resolve()
            if full.is_relative_to(REPO) and full.is_file():
                files.add(full)
    return sorted(files)


CODE = code_files()


def models():
    files = [DIR/"h55_gate.npz", LOCAL/"round65_split.json", LOCAL/"selection.json"]
    for s in SEEDS:
        files += [DIR/f"{m}_{s}.pt" for m in ("h5_fusion", "h54_linear", "h57", "h58_hard")]
        files.append(calibration(s))
    return files


def manifest(map_path):
    files = models()
    missing = [str(f) for f in [*files, *(REPO/t for t in TEXTS), Path(map_path)] if not Path(f).exists()]
    if missing:
        raise SystemExit("Missing round 6.5 inputs:\n  " + "\n  ".join(missing))
    map_hash = sha256(map_path)
    if map_hash != json.loads(FREEZE.read_text(encoding="utf-8"))["map_sha256"]:
        raise SystemExit("The map differs from the one recorded in the Singapore freeze")
    return dict(texts={t: text_hash(REPO/t) for t in TEXTS}, map_sha256=map_hash, split=digest(),
                files={name(f): sha256(f) for f in files}, seeds=list(SEEDS), variants=list(selected()),
                environment=environment(), code={name(f): text_hash(f) for f in CODE})


def output(variant, seed):
    return folder("holdout")/f"confirm_{variant}_{seed}.npz"


def lock(map_path):
    current = manifest(map_path)
    text = json.dumps(current, sort_keys=True, indent=2) + "\n"
    if LOCK.exists():
        changed = differences(json.loads(LOCK.read_text(encoding="utf-8")), current)
        if changed:
            raise SystemExit(f"A different round 6.5 lock exists; changed: {changed}")
        print("Lock unchanged", stamp(current))
    else:
        if (folder("holdout")/"replay.npz").exists():
            raise SystemExit("The holdout was ingested before the lock")
        LOCK.write_bytes(text.encode())
        print("Locked", stamp(current))
    PUBLIC.write_bytes(text.encode())
    print("Commit and push results/round65_lock.json before ingesting the holdout")


def check_lock(map_path=None):
    if not LOCK.exists() or not PUBLIC.exists():
        raise SystemExit("Run `python -m experiments.round65_confirm lock MAP` and commit results/round65_lock.json first")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    if json.loads(PUBLIC.read_text(encoding="utf-8")) != locked:
        raise SystemExit("results/round65_lock.json differs from the lock used for replay")
    if map_path is not None:
        changed = differences(locked, manifest(map_path))
        if changed:
            raise SystemExit(f"Round 6.5 lock mismatch: {changed}")
    return stamp(locked)


def status(map_path):
    done = sorted(p.name for p in folder("holdout").glob("confirm_*.npz"))
    print(len(done), "of", len(selected())*len(SEEDS), "replays saved")
    if not LOCK.exists():
        print("No round 6.5 lock")
        return False
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    changed = differences(locked, manifest(map_path))
    print("Lock", stamp(locked), "matches" if not changed else f"MISMATCH {changed}")
    return not changed


def holdout(lock_id):
    summary = json.loads(summary_path("holdout").read_text(encoding="utf-8"))
    if summary["split_sha256"] != json.loads((RESULTS/"round65_split.json").read_text(encoding="utf-8"))["sha256"]["holdout"]:
        raise SystemExit("The holdout summary does not match the split record")
    return load_part("holdout")


def evaluate(map_path, seed):
    assert seed in SEEDS
    lock_id = check_lock(map_path)
    todo = [v for v in selected() if not output(v, seed).exists()]
    if not todo:
        print(seed, "already complete", flush=True)
        return
    d = holdout(lock_id)
    for variant in todo:
        p = policy(seed, map_path, variant if variant == "calibrated" else "switch")
        assert set(p.gate["drives"]).isdisjoint(d["parent"])
        p.variant, p.active, p.world, p.weights = "switch", [], [], []
        rings = list(p.layers[1].values()) + p.layers[2]
        trace = run(p, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        values = stats(trace, d, rings)
        save_atomic(output(variant, seed), seed=seed, variant=variant, lock=lock_id, split=digest(),
                    T=d["T"], parent=d["parent"], first=p.first, active=np.stack(p.active, 1),
                    **{k: values[k] for k in METRICS})
        print(seed, variant, round(float(values["mean_error"].mean()), 5), "saved", flush=True)


def verdict(rows, variant):
    """Plan criteria on the holdout: inconclusive, rejected, confirmed or not confirmed."""
    cohort, metric, sign, stat, limit = PRIMARY[variant]
    primary = rows[cohort, metric]
    value = float(primary[stat])
    results = [["P1", cohort, metric, stat, f"{sign} {limit}", value, value < limit if sign == "<" else value > limit]]
    for label, cohort, metric, stat, limit in GUARDS:
        value = float(rows[cohort, metric][stat])
        results.append([label, cohort, metric, stat, f"<= {limit}", value, value <= limit])
    if int(primary["drives"]) < 2:
        decision = "inconclusive"
    elif not all(r[-1] for r in results[1:]):
        decision = "rejected"
    elif results[0][-1]:
        decision = "confirmed"
    else:
        decision = "not confirmed"
    return results, decision


def report():
    lock_id = check_lock()
    variants = selected()
    d = holdout(lock_id)
    runs = {}
    for seed in SEEDS:
        for v in variants:
            with np.load(output(v, seed)) as z:
                assert (int(z["seed"]), z["variant"].item(), z["lock"].item()) == (seed, v, lock_id)
                assert z["split"].item() == digest()
                np.testing.assert_array_equal(z["T"], d["T"])
                runs[v, seed] = {k: z[k].astype(float) for k in METRICS}
    g, wanted = cohorts_with_map(d)
    rows = table(d, g, runs, wanted, variants)
    write_table(RESULTS/"round65_confirm_scores.csv", rows, variants)
    keyed = {(r[1], r[2]): dict(zip(("clips", "drives", "a", "b", "difference", "low", "high"), r[3:10]))
             for r in rows if r[0] == "all seeds"}
    results, decision = verdict(keyed, variants[1])
    with (RESULTS/"round65_confirm_decision.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "cohort", "metric", "statistic", "rule", "value", "passed"])
        w.writerows([*r[:5], f"{r[5]:.6f}", r[6]] for r in results)
        w.writerow(["verdict", variants[1], "", "", "", "", decision])
    for r in results:
        print(*r[:5], f"{r[5]:+.4f}", "pass" if r[6] else "FAIL", sep=" | ")
    print("Verdict for", variants[1] + ":", decision)


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    command = sys.argv[1]
    if command == "select":
        select()
    elif command == "lock":
        lock(Path(sys.argv[2]))
    elif command == "status":
        status(Path(sys.argv[2]))
    elif command == "eval":
        evaluate(Path(sys.argv[2]), int(sys.argv[3]))
    elif command == "eval-all":
        for s in SEEDS:
            evaluate(Path(sys.argv[2]), s)
    elif command == "report":
        report()
    else:
        raise SystemExit(f"Unknown command {command!r}")
