"""V3.2 input checks and minimal private GPU transfer archive."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "artifacts/v2"
OUT = ROOT / "artifacts/v3"
PARTS = ("train0", "train1", "train2", "pit0", "pit1", "pit2", "train3", "pit3")
DATA = [f"artifacts/v2/samples_{p}.npz" for p in PARTS] + [
    f"artifacts/v2/segments_{c}.npz" for c in ("boston", "pittsburgh")]
CODE = ["src/features/hdmap.py", "src/features/signals.py", "src/datasets/scene_context.py",
        "src/models/v2_diffusion.py", "src/models/v2_planner.py", "experiments/v2_train.py",
        "experiments/v2_p2_train.py", "v3/__init__.py", "v3/temporal.py", "v3/train.py",
        "v3/prepare.py", "v3/run.sh", "results/v2_p2a_choice.json"]
MANIFEST = "results/v3_training_inputs.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprints():
    return {p: digest(ROOT/p) if p in DATA else
            hashlib.sha256((ROOT/p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in DATA + CODE}


def check_disjoint(seen, values, part):
    values = set(values)
    if not values or seen.intersection(values):
        raise ValueError(f"Missing or overlapping IDs in {part}")
    seen.update(values)


def inspect():
    if json.loads((ROOT/CODE[-1]).read_bytes())["chosen"] != "A3":
        raise ValueError("Recipe drift")
    parents, anchors, parts = set(), set(), {}
    for name in PARTS + ("boston", "singapore"):
        with np.load(POOL/f"samples_{name}.npz") as z:
            drives, ids = z["parent"], z["T"]
            if len(ids) != len(set(ids)) or len(drives) != len(ids):
                raise ValueError(f"Invalid clip IDs in {name}")
            check_disjoint(parents, drives, name)
            check_disjoint(anchors, ids, name)
            if name not in PARTS:
                continue
            mask = z["agent_mask"]
            n = len(ids)
            if not (np.array_equal(z["clip"], np.tile(np.arange(n), 7)) and
                    np.array_equal(z["tick"], np.repeat(np.arange(0,31,5), n)) and
                    np.array_equal(mask, z["agents"][:,:,-1,6] > .5) and
                    np.isfinite(z["target"]).all() and np.all(np.diff(z["times"], axis=1)>0)
                    and np.allclose(z["times"][:,-1], 0)):
                raise ValueError(f"Invalid rows in {name}")
            parts[name] = dict(drives=len(set(drives)), clips=n, rows=len(mask),
                               empty=int((mask.sum(1)==0).sum()))
    return dict(parts=parts, recipe="A3", development_ids_checked=["boston","singapore"],
                totals={split:{k:sum(parts[p][k] for p in group) for k in ("drives","clips","rows")}
                        for split,group in (("train",PARTS[:6]),("validation",PARTS[6:]))},
                sha256=fingerprints())


def verify():
    report = json.loads((ROOT/MANIFEST).read_bytes())
    if report["sha256"] != fingerprints():
        raise ValueError("Training package drift")
    return report


def prepare():
    report = inspect()
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, sort_keys=True, indent=2)+"\n"
    (ROOT/MANIFEST).write_text(text, encoding="utf8", newline="\n")
    key = hashlib.sha256(text.encode()).hexdigest()[:12]
    path = OUT/f"v32_gpu_{key}.zip"
    if not path.exists():
        temp = path.with_suffix(".partial")
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for p in DATA + CODE + [MANIFEST]:
                if p in DATA:
                    archive.write(ROOT/p, p)
                else:
                    archive.writestr(p, (ROOT/p).read_bytes().replace(b"\r\n", b"\n"))
        temp.rename(path)
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(DATA + CODE + [MANIFEST]) or archive.testzip():
            raise ValueError("Invalid ZIP")
    print(report["totals"], path, path.stat().st_size, digest(path))


if __name__ == "__main__":
    prepare()
