"""Freeze G, the planner P2 selected (docs/v2_dev.md, "G frozen").

    python -m experiments.v2_freeze freeze
    python -m experiments.v2_freeze check

`freeze` writes results/v2_g_freeze.json: G's definition, the SHA-256 of its three diffusion
models, the round 8 lock whose files hold R0's planner (each file checked against that lock),
the P2 records that chose G, and a fingerprint of every repository source G runs on. It never
overwrites a different freeze. `check` recomputes everything and lists what differs.

After the freeze, G's code is fixed: tests/test_v2_freeze.py fails if any fingerprinted source
changes. Later work (P3, P5, round 9) goes into new modules.
"""
import hashlib
import inspect
import json
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FREEZE = REPO/"results"/"v2_g_freeze.json"
ROUND8_LOCK = REPO/"results"/"round8_lock.json"
SEEDS = (17, 37, 73)
RECORDS = ("results/v2_p2a_choice.json", "results/v2_p2_selection.json", "results/v2_p2c_selection.json",
           "results/v2_p2d_selection.json") + tuple(f"results/v2_p2_train_D_route_{s}.json" for s in SEEDS)
# The modules G is built and replayed from; their repository sources form the code closure.
# src.datasets.route holds how a route is extracted from a log, which round 9 will apply to its drives.
ENTRY = ("src.simulation.v2_policy", "src.simulation.runner_v2", "src.datasets.route", "src.models.mpc_hold",
         "src.models.mpc", "src.evaluation.replay", "experiments.round65_calibrate", "experiments.round8_mpc")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(path):
    """Text with Windows line endings normalised, as in every earlier lock."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def definition():
    """G as P2d chose it, read from the code that runs it."""
    from experiments.v2_p2_dev import HYBRIDS, MODELS
    from src.models.v2_diffusion import STEPS, hybrid
    defaults = inspect.signature(hybrid).parameters
    assert HYBRIDS["HS"] == "switch" and MODELS["D_route"] == ("diffusion", "route")
    return dict(name="D_route HS", head="diffusion", variant="route", recipe="A3", seeds=list(SEEDS),
                samples=16, steps=STEPS, noise_key="(seed, clip, tick)", mode="switch",
                slow=defaults["slow"].default, reach=defaults["reach"].default,
                above="medoid of the sixteen samples", below="R0's planner, as replayed for R1 in round 8",
                executor="H2", models=[f"artifacts/v2/p2_D_route_{s}.pt" for s in SEEDS])


def closure():
    """Repository sources loaded by G's entry modules, found in a fresh interpreter."""
    code = ("import sys, importlib\n"
            f"for m in {list(ENTRY)!r}: importlib.import_module(m)\n"
            "print('\\n'.join(sorted(getattr(m, '__file__', None) or '' for m in list(sys.modules.values()))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout
    files = set()
    for line in out.splitlines():
        if line.endswith(".py"):
            path = Path(line).resolve()
            if path.is_relative_to(REPO) and path.is_file():
                files.add(path.relative_to(REPO).as_posix())
    return sorted(files)


def round8_files():
    """Every file the round 8 lock hashed, checked against it; R0's planner is among them."""
    locked = json.loads(ROUND8_LOCK.read_text(encoding="utf-8"))["files"]
    changed = [f for f, h in locked.items() if not (REPO/f).exists() or sha256(REPO/f) != h]
    return locked, changed


def manifest():
    import numpy
    import torch
    missing = [p for p in definition()["models"] + list(RECORDS) if not (REPO/p).exists()]
    if missing:
        raise SystemExit("Missing:\n  " + "\n  ".join(missing))
    _, changed = round8_files()
    if changed:
        raise SystemExit("These round 8 files differ from results/round8_lock.json:\n  " + "\n  ".join(changed))
    return dict(definition=definition(),
                models={p: sha256(REPO/p) for p in definition()["models"]},
                round8_lock=text_hash(ROUND8_LOCK),
                records={p: text_hash(REPO/p) for p in RECORDS},
                code={p: text_hash(REPO/p) for p in closure()},
                environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=numpy.__version__))


def differences(frozen, current):
    keys = []
    for key in sorted(set(frozen) | set(current)):
        a, b = frozen.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict) and key != "definition":
            keys += [f"{key}:{k}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        elif a != b:
            keys.append(key)
    return keys


def freeze():
    current = manifest()
    if FREEZE.exists():
        changed = differences(json.loads(FREEZE.read_text(encoding="utf-8")), current)
        changed = [c for c in changed if not c.startswith("environment")]
        if changed:
            raise SystemExit(f"A different G freeze exists; changed: {changed}")
        print("G freeze unchanged")
        return
    FREEZE.write_text(json.dumps(current, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"Froze G: {len(current['code'])} sources, {len(current['models'])} models, "
          f"{len(current['records'])} records. Commit {FREEZE.relative_to(REPO)}.")


def check():
    if not FREEZE.exists():
        raise SystemExit("No G freeze yet; run `python -m experiments.v2_freeze freeze`")
    changed = [c for c in differences(json.loads(FREEZE.read_text(encoding="utf-8")), manifest())
               if not c.startswith("environment")]
    print("G freeze matches" if not changed else f"G freeze MISMATCH: {changed}")
    if changed:
        raise SystemExit(1)


if __name__ == "__main__":
    {"freeze": freeze, "check": check}[sys.argv[1]]()
