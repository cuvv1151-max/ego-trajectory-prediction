"""Round 6b: frozen systems on the locked Singapore test drives (docs/singapore.md, Amendment 1).

    python -m experiments.singapore_eval lock MAP
    python -m experiments.singapore_eval status MAP
    python -m experiments.singapore_eval eval MAP SEED
    python -m experiments.singapore_eval eval-all MAP

The lock fingerprints the protocol texts, the ingested cache, the map, every model, the code
and the runtime. Replays refuse to start on any mismatch, replay every clip for every system
and never overwrite an existing output.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.history59 import DIR, SEEDS, METRICS, Mix, restore, revision
from experiments.multicity_split import OUT as JOINT, digest
from experiments.round6 import (THREADS, sha256, text_hash, environment, differences, stamp,
                                save_atomic, name)
from experiments.singapore_freeze import PUBLIC as FREEZE, LOCAL
from experiments.singapore_prepare import SUMMARY, TEST
from experiments.train_distill import load_student
from experiments.train_joint import verified
from src.evaluation.replay import stats
from src.features.hdmap import read_map
from src.models.start import Expert
from src.simulation.replay import run

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO/"results"/"singapore_lock.json"
LOCK = LOCAL/"eval_lock.json"
SYSTEMS = ("student", "hard", "weighted", "switch")
MODES = SYSTEMS[1:]
TEXTS = ("docs/singapore.md", "configs/singapore.yaml", "results/singapore_freeze.json",
         "results/singapore_amendment.json", "results/singapore_ingest.json")


def code_files():
    files = {Path(__file__).resolve(), REPO/"experiments"/"singapore_report.py",
             REPO/"experiments"/"round6_report.py", REPO/"experiments"/"evaluate_temporal.py"}
    for key, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if key != "__main__" and path and path.endswith(".py") and Path(path).is_absolute():
            full = Path(path).resolve()
            if full.is_relative_to(REPO) and full.is_file():
                files.add(full)
    return sorted(files)


CODE = code_files()


def models():
    files = [DIR/"h55_gate.npz"]
    for s in SEEDS:
        files += [JOINT/f"{m}_{s}.pt" for m in ("mixed", "hdmap_geometry", "one", "multi", "student")]
        files += [DIR/f"{m}_{s}.pt" for m in ("h5_fusion", "h54_linear", "h57", "h58_hard")]
    return files


def manifest(map_path):
    data = [TEST/"replay.npz", LOCAL/"selection.json", *models()]
    missing = [str(f) for f in [*data, *(REPO/t for t in TEXTS), Path(map_path)] if not Path(f).exists()]
    if missing:
        raise SystemExit("Missing round 6b inputs:\n  " + "\n  ".join(missing))
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    map_hash = sha256(map_path)
    if map_hash != freeze["map_sha256"]:
        raise SystemExit("The map differs from the one recorded in the Singapore freeze")
    if sha256(TEST/"replay.npz") != summary["cache_sha256"]:
        raise SystemExit("The test cache differs from the published ingestion summary")
    return dict(texts={t: text_hash(REPO/t) for t in TEXTS}, map_sha256=map_hash,
                files={name(f): sha256(f) for f in data}, split=digest(), student_split=verified(),
                seeds=list(SEEDS), systems=list(SYSTEMS), environment=environment(),
                code={name(f): text_hash(f) for f in CODE})


def output(system, seed):
    return LOCAL/f"eval_{system}_{seed}.npz"


def lock(map_path):
    current = manifest(map_path)
    text = json.dumps(current, sort_keys=True, indent=2) + "\n"
    if LOCK.exists():
        changed = differences(json.loads(LOCK.read_text(encoding="utf-8")), current)
        if changed:
            raise SystemExit(f"A different round 6b lock exists; changed: {changed}")
        print("Lock unchanged", stamp(current))
    else:
        if any(LOCAL.glob("eval_*_*.npz")):
            raise SystemExit("Round 6b outputs exist without a lock")
        LOCK.write_bytes(text.encode())
        print("Locked", stamp(current))
    PUBLIC.write_bytes(text.encode())
    print("Commit and push results/singapore_lock.json before the first replay")


def check_lock(map_path=None):
    """Full check before replay; the report passes no map and checks everything else."""
    if not LOCK.exists() or not PUBLIC.exists():
        raise SystemExit("Run `python -m experiments.singapore_eval lock MAP` and commit "
                         "results/singapore_lock.json first")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    if json.loads(PUBLIC.read_text(encoding="utf-8")) != locked:
        raise SystemExit("results/singapore_lock.json differs from the lock used for replay")
    if map_path is not None:
        changed = differences(locked, manifest(map_path))
        if changed:
            raise SystemExit(f"Round 6b lock mismatch: {changed}")
    return stamp(locked)


def status(map_path):
    done = sorted(p.name for p in LOCAL.glob("eval_*_*.npz"))
    print(len(done), "of", len(SYSTEMS)*len(SEEDS), "replays saved")
    if not LOCK.exists():
        print("No round 6b lock")
        return False
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    changed = differences(locked, manifest(map_path))
    print("Lock", stamp(locked), "matches" if not changed else f"MISMATCH {changed}")
    return not changed


def load_test():
    with np.load(TEST/"replay.npz") as z:
        return dict(z)


class First:
    """Record the first plan of a policy without changing what it returns."""

    def __init__(self, policy):
        self.policy, self.first = policy, None

    def plan(self, mode, pose, raw, actors):
        plan = self.policy.plan(mode, pose, raw, actors)
        if self.first is None:
            self.first = np.array(plan)
        return plan


def evaluate(map_path, seed):
    assert seed in SEEDS
    lock_id = check_lock(map_path)
    todo = [s for s in SYSTEMS if not output(s, seed).exists()]
    if not todo:
        print(seed, "already complete", flush=True)
        return
    d = load_test()
    layers = read_map(Path(map_path))
    rings = list(layers[1].values()) + layers[2]
    args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
    n = len(d["T"])
    mix = None
    for system in todo:
        extra = {}
        if system == "student":
            policy = First(load_student(layers, d["parent"], seed, "student"))
            trace = run(policy, "greedy", *args)
            first = policy.first
        else:
            if mix is None:
                with np.load(DIR/"h55_gate.npz") as a:
                    gate = dict(a)
                assert gate["split"].item() == digest() and set(gate["drives"]).isdisjoint(d["parent"])
                mix = Mix(gate, seed, Path(map_path), "lead")
                mix.hard = restore(Expert(), "h58_hard", seed)
                mix.weighted = restore(Expert(), "h57", seed)
                mix.router = None
            mix.variant, mix.active, mix.world, mix.weights = system, [], [], []
            trace = run(mix, "greedy", *args)
            first = mix.first
            extra = dict(active=np.stack(mix.active, 1), weight=np.stack(mix.weights, 1),
                         revision=revision(np.stack(mix.world, 1)))
            assert extra["active"].shape == (n, 12)
        values = stats(trace, d, rings)
        assert first.shape == (n, 6, 2)
        save_atomic(output(system, seed), seed=seed, system=system, lock=lock_id, T=d["T"],
                    parent=d["parent"], first=first, **extra, **{k: values[k] for k in METRICS})
        print(seed, system, round(float(values["mean_error"].mean()), 5), "saved", flush=True)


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
        for seed in SEEDS:
            evaluate(Path(sys.argv[2]), seed)
    else:
        raise SystemExit(f"Unknown command {command!r}")
