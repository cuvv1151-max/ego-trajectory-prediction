"""Round 6a: frozen low-speed routing on the Boston test drives (docs/round6_protocol.md).

    python -m experiments.round6 lock
    python -m experiments.round6 status
    python -m experiments.round6 eval MAP PART SEED
    python -m experiments.round6 eval-all MAP

The lock fingerprints the protocol, code, models, test data, student results and runtime.
Replays refuse to start if any of them differs from the lock, replay every clip
without the development reuse shortcut, and never overwrite an existing output.
"""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import torch

from experiments.history55 import DIR, SEEDS, METRICS, digest
from experiments.history59 import Mix, restore, revision
from experiments.multicity_split import ROOT, TEST, load
from src.evaluation.replay import stats
from src.models.start import Expert
from src.simulation.replay import run

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO/"docs"/"round6_protocol.md"
PUBLIC = REPO/"results"/"round6_lock.json"
LOCK = DIR/"round6_lock.json"
MODES = ("hard", "weighted", "switch")
PARTS = TEST
MODELS = ("h5_fusion", "h54_linear", "h57", "h58_hard")
THREADS = 2


def code_files():
    """Repository sources loaded by this module, plus the report and its bootstrap."""
    files = {Path(__file__).resolve(), REPO/"experiments"/"round6_report.py",
             REPO/"experiments"/"evaluate_temporal.py"}
    for key, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        # Some extension modules report bare names such as "_ops.py"; keep real absolute files only.
        if key != "__main__" and path and path.endswith(".py") and Path(path).is_absolute():
            full = Path(path).resolve()
            if full.is_relative_to(REPO) and full.is_file():
                files.add(full)
    return sorted(files)


# Snapshot at import, so lock, replay and report fingerprint the same import closure.
CODE = code_files()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(path):
    """Hash text with normalised line endings so Windows and Linux checkouts agree."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inputs_used():
    files = [DIR/"h55_gate.npz"]
    files += [DIR/f"{m}_{s}.pt" for s in SEEDS for m in MODELS]
    files += [ROOT/p/"replay.npz" for p in PARTS]
    files += [ROOT/f"eval_{p}_{s}.npz" for p in PARTS for s in SEEDS]
    return files


def environment():
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, mkl=bool(torch.backends.mkl.is_available()),
                threads=torch.get_num_threads())


def name(path):
    """Repository-relative name, so the lock does not depend on where the clone lives."""
    full = Path(path).resolve()
    return full.relative_to(REPO).as_posix() if full.is_relative_to(REPO) else full.as_posix()


def manifest():
    files = inputs_used()
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit("Missing round 6 inputs:\n  " + "\n  ".join(missing))
    names = [name(f) for f in files]
    assert len(set(names)) == len(names)
    return dict(protocol=text_hash(PROTOCOL), split=digest(), parts=list(PARTS), seeds=list(SEEDS),
                modes=list(MODES), environment=environment(),
                files={k: sha256(f) for k, f in zip(names, files)},
                code={name(f): text_hash(f) for f in CODE})


def stamp(m):
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()


def differences(locked, current):
    keys = sorted(k for k in set(locked) | set(current) if locked.get(k) != current.get(k))
    for group in ("files", "code"):
        if group in keys:
            a, b = locked.get(group, {}), current.get(group, {})
            keys.remove(group)
            keys += [f"{group}:{k}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return keys


def output(part, mode, seed):
    return DIR/f"r6_{part}_{mode}_{seed}.npz"


def lock():
    current = manifest()
    text = json.dumps(current, sort_keys=True, indent=2) + "\n"
    if LOCK.exists():
        changed = differences(json.loads(LOCK.read_text(encoding="utf-8")), current)
        if changed:
            raise SystemExit(f"A different round 6 lock exists; changed: {changed}")
        print("Lock unchanged", stamp(current))
    else:
        if any(DIR.glob("r6_*.npz")):
            raise SystemExit("Round 6 outputs exist without a lock")
        LOCK.write_bytes(text.encode())
        print("Locked", stamp(current))
    PUBLIC.write_bytes(text.encode())
    print("Commit and push", PUBLIC.relative_to(REPO).as_posix(), "before the first replay")


def check_lock():
    if not LOCK.exists() or not PUBLIC.exists():
        raise SystemExit("Run `python -m experiments.round6 lock` and commit results/round6_lock.json first")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    if json.loads(PUBLIC.read_text(encoding="utf-8")) != locked:
        raise SystemExit("results/round6_lock.json differs from the lock used for replay")
    changed = differences(locked, manifest())
    if changed:
        raise SystemExit(f"Round 6 lock mismatch: {changed}")
    return stamp(locked)


def status():
    done = sorted(p.name for p in DIR.glob("r6_*.npz"))
    print(len(done), "of", len(PARTS)*len(SEEDS)*len(MODES), "replays saved")
    if not LOCK.exists():
        print("No round 6 lock")
        return False
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    changed = differences(locked, manifest())
    print("Lock", stamp(locked), "matches" if not changed else f"MISMATCH {changed}")
    return not changed


def save_atomic(dest, **arrays):
    tmp = dest.with_name(dest.name + ".partial")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, dest)


def evaluate(path, part, seed):
    assert part in PARTS and seed in SEEDS
    lock_id = check_lock()
    todo = [m for m in MODES if not output(part, m, seed).exists()]
    if not todo:
        print(part, seed, "already complete", flush=True)
        return
    with np.load(DIR/"h55_gate.npz") as a:
        gate = dict(a)
    d = load(part)
    assert gate["split"].item() == digest() and set(gate["drives"]).isdisjoint(d["parent"])
    p = Mix(gate, seed, path, "lead")
    p.hard = restore(Expert(), "h58_hard", seed)
    p.weighted = restore(Expert(), "h57", seed)
    p.router = None
    rings = list(p.layers[1].values()) + p.layers[2]
    n = len(d["T"])
    for mode in todo:
        p.variant, p.active, p.world, p.weights = mode, [], [], []
        trace = run(p, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        values = stats(trace, d, rings)
        active, weight = np.stack(p.active, 1), np.stack(p.weights, 1)
        assert active.shape == weight.shape == (n, 12)
        save_atomic(output(part, mode, seed), seed=seed, mode=mode, part=part, split=digest(),
                    lock=lock_id, T=d["T"], parent=d["parent"], first=p.first, active=active,
                    weight=weight, revision=revision(np.stack(p.world, 1)),
                    **{k: values[k] for k in METRICS})
        print(part, seed, mode, round(float(values["mean_error"].mean()), 5), "saved", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    command = sys.argv[1]
    if command == "lock":
        lock()
    elif command == "status":
        status()
    elif command == "eval":
        evaluate(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif command == "eval-all":
        for part in PARTS:
            for seed in SEEDS:
                evaluate(Path(sys.argv[2]), part, seed)
    else:
        raise SystemExit(f"Unknown command {command!r}")
