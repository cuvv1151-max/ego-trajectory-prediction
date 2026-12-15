"""Round 8 confirmation on the last 70 untouched Singapore drives (docs/round8_plan.md).

    python -m experiments.round8_confirm lock MAP
    python -m experiments.round8_confirm status MAP
    python -m experiments.round8_confirm eval MAP SEED
    python -m experiments.round8_confirm eval-all MAP
    python -m experiments.round8_confirm report

The selection comes from results/round8_selection.json (round8_mpc select). `lock` fingerprints
the plan, records, models, map, code and runtime; its public copy unseals the test drives for
`round8_prepare`. Replays refuse on any mismatch and never overwrite. `report` decides C1 and C3
once and adds the descriptive tables.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.history55 import DIR, SEEDS, digest
from experiments.multicity_split import OUT as JOINT
from experiments.round6 import THREADS, differences, environment, name, save_atomic, sha256, stamp, text_hash
from experiments.round65_calibrate import path as calibration, policy, table
from experiments.round6_report import cohorts
from experiments.round7_confirm import ROWS, contact_side, keyed, passes, write
from experiments.round7_mpc import METRICS
from experiments.round8_mpc import CONFIG, SELECTION
from experiments.round8_prepare import FOLDER, LOCK as PUBLIC, load_test
from experiments.singapore_eval import First
from experiments.singapore_freeze import LOCAL, PUBLIC as FREEZE
from experiments.train_distill import load_student
from experiments.train_joint import verified
from src.evaluation.replay import stats
from src.features.hdmap import read_map
from src.models import mpc, mpc_hold
from src.simulation.executor import Pursuit, run_with
from src.simulation.replay import run

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO/"results"
LOCK = LOCAL/"round8_lock.json"
TEXTS = ("docs/round8_plan.md", "results/round8_selection.json", "results/round7_split.json",
         "results/singapore_freeze.json")
# comparison: (reference, system), primary (cohort, metric, statistic, sign, limit), guardrails.
PAIRS = {"C1": ("R0", "R1"), "C3": ("S", "R0")}
PRIMARY = {"C1": ("all", "overlap", "high", "<", 0.), "C3": ("all", "mean_error", "high", "<", 0.)}
GUARDS = {"C1": (("G1", "hold", "reaches_2m", "high", "<=", .015), ("G2", "all", "off_map", "difference", "<=", .005),
                 ("G3", "all", "mean_error", "difference", "<=", .05), ("G4", "near", "reaches_2m", "difference", ">=", -.02)),
          "C3": (("G2", "all", "off_map", "difference", "<=", .005), ("G3", "all", "overlap", "difference", "<=", .005))}


def selected():
    return json.loads(SELECTION.read_text(encoding="utf-8"))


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
    files = [DIR/"h55_gate.npz", LOCAL/"round7_split.json", LOCAL/"round65_split.json", LOCAL/"selection.json"]
    for s in SEEDS:
        files += [JOINT/f"{m}_{s}.pt" for m in ("mixed", "hdmap_geometry", "one", "multi", "student")]
        files += [DIR/f"{m}_{s}.pt" for m in ("h5_fusion", "h54_linear", "h57", "h58_hard")]
        files.append(calibration(s))
    return files


def manifest(map_path):
    files = models()
    missing = [str(f) for f in [*files, *(REPO/t for t in TEXTS), Path(map_path)] if not Path(f).exists()]
    if missing:
        raise SystemExit("Missing round 8 inputs:\n  " + "\n  ".join(missing))
    map_hash = sha256(map_path)
    if map_hash != json.loads(FREEZE.read_text(encoding="utf-8"))["map_sha256"]:
        raise SystemExit("The map differs from the one recorded in the Singapore freeze")
    record = selected()
    return dict(texts={t: text_hash(REPO/t) for t in TEXTS}, map_sha256=map_hash, split=digest(),
                student_split=verified(), files={name(f): sha256(f) for f in files}, seeds=list(SEEDS),
                systems=record["systems"], candidate=record["chosen"], config=CONFIG,
                environment=environment(), code={name(f): text_hash(f) for f in CODE})


def output(system, seed):
    return FOLDER/f"confirm_{system}_{seed}.npz"


def lock(map_path):
    current = manifest(map_path)
    text = json.dumps(current, sort_keys=True, indent=2) + "\n"
    if LOCK.exists():
        changed = differences(json.loads(LOCK.read_text(encoding="utf-8")), current)
        if changed:
            raise SystemExit(f"A different round 8 lock exists; changed: {changed}")
        print("Lock unchanged", stamp(current))
    else:
        if (FOLDER/"replay.npz").exists():
            raise SystemExit("The round 8 test drives were ingested before the lock")
        LOCK.write_bytes(text.encode())
        print("Locked", stamp(current))
    PUBLIC.write_bytes(text.encode())
    print("Commit and push results/round8_lock.json before ingesting the test drives")


def check_lock(map_path=None):
    if not LOCK.exists() or not PUBLIC.exists():
        raise SystemExit("Run `python -m experiments.round8_confirm lock MAP` and commit results/round8_lock.json first")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    if json.loads(PUBLIC.read_text(encoding="utf-8")) != locked:
        raise SystemExit("results/round8_lock.json differs from the lock used for replay")
    if map_path is not None:
        changed = differences(locked, manifest(map_path))
        if changed:
            raise SystemExit(f"Round 8 lock mismatch: {changed}")
    return stamp(locked)


def status(map_path):
    done = sorted(p.name for p in FOLDER.glob("confirm_*.npz"))
    print(len(done), "of", len(selected()["systems"])*len(SEEDS), "replays saved")
    if not LOCK.exists():
        print("No round 8 lock")
        return False
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    changed = differences(locked, manifest(map_path))
    print("Lock", stamp(locked), "matches" if not changed else f"MISMATCH {changed}")
    return not changed


def replay(system, seed, map_path, d, layers):
    args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
    if system == "S":
        return run(First(load_student(layers, d["parent"], seed, "student")), "greedy", *args)
    p = policy(seed, map_path, "calibrated")
    assert set(p.gate["drives"]).isdisjoint(d["parent"])
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    if system == "R0":
        return run_with(p, Pursuit(), *args)
    area = mpc.Drivable(list(layers[1].values()) + layers[2])
    ex = mpc_hold.make(selected()["chosen"], area, mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
    return run_with(p, ex, *args)


def evaluate(map_path, seed):
    assert seed in SEEDS
    lock_id = check_lock(map_path)
    todo = [s for s in selected()["systems"] if not output(s, seed).exists()]
    if not todo:
        print(seed, "already complete", flush=True)
        return
    d = load_test()
    layers = read_map(Path(map_path))
    rings = list(layers[1].values()) + layers[2]
    for system in todo:
        start = time.time()
        trace = replay(system, seed, map_path, d, layers)
        seconds = time.time()-start
        values = stats(trace, d, rings)
        save_atomic(output(system, seed), seed=seed, system=system, lock=lock_id, split=digest(), T=d["T"],
                    parent=d["parent"], seconds=seconds, side=contact_side(trace, d),
                    **{k: values[k] for k in METRICS})
        print(seed, system, round(float(values["mean_error"].mean()), 5), f"({seconds:.0f} s) saved", flush=True)


def verdict(rows, comparison):
    cohort, metric, stat, sign, limit = PRIMARY[comparison]
    primary = rows[cohort, metric]
    results = [["P1", cohort, metric, stat, f"{sign} {limit}", primary[stat], passes(primary[stat], sign, limit)]]
    for label, c, m, s, sign_, limit_ in GUARDS[comparison]:
        results.append([label, c, m, s, f"{sign_} {limit_}", rows[c, m][s], passes(rows[c, m][s], sign_, limit_)])
    if primary["drives"] < 2:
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
    record = selected()
    d = load_test()
    runs, seconds, sides = {}, {}, {}
    for seed in SEEDS:
        for system in record["systems"]:
            with np.load(output(system, seed)) as z:
                assert (int(z["seed"]), z["system"].item(), z["lock"].item()) == (seed, system, lock_id)
                np.testing.assert_array_equal(z["T"], d["T"])
                runs[system, seed] = {k: z[k].astype(float) for k in METRICS}
                seconds[system, seed], sides[system, seed] = float(z["seconds"]), z["side"]
    g = cohorts(d)
    g["on_map"] = d["on_map"].astype(bool)
    scores, decisions = [], []
    for comparison in record["comparisons"]:
        reference, system = PAIRS[comparison]
        rows = table(d, g, runs, ROWS, (reference, system))
        scores += [[comparison, reference, system, r[0].replace(" ", "_"), *r[1:5], *(f"{v:.6f}" for v in r[5:10]),
                    *r[10:]] for r in rows]
        results, decision = verdict(keyed(rows), comparison)
        decisions += [[comparison, *r[:5], f"{r[5]:.6f}", r[6]] for r in results]
        decisions.append([comparison, "verdict", "", "", "", "", "", decision])
        for r in results:
            print(comparison, *r[:5], f"{r[5]:+.4f}", "pass" if r[6] else "FAIL", sep=" | ")
        print(f"Verdict for {comparison} ({system} against {reference}): {decision}")
    head = ["comparison", "reference", "system", "seeds", "cohort", "metric", "clips", "drives", "reference_value",
            "system_value", "difference", "low", "high", "drives_lower", "drives_tied", "drives_higher"]
    write(RESULTS/"round8_confirm_scores.csv", head, scores)
    write(RESULTS/"round8_confirm_decision.csv", ["comparison", "criterion", "cohort", "metric", "statistic", "rule",
                                                  "value", "passed"], decisions)
    extra = []
    for system in record["systems"]:
        side = np.stack([sides[system, s] for s in SEEDS])
        extra.append([system, f"{(side == 1).mean():.6f}", f"{(side == 2).mean():.6f}",
                      *(f"{seconds[system, s]:.1f}" for s in SEEDS)])
    write(RESULTS/"round8_confirm_contacts.csv", ["system", "first_contact_ahead", "first_contact_other",
                                                   *(f"seconds_{s}" for s in SEEDS)], extra)
    for row in extra:
        print("contacts and run time:", *row, sep=" | ")


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    command = sys.argv[1]
    if command == "lock":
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
