"""Lock a new drive split before processing any remaining Pittsburgh databases."""
import json
import hashlib
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiments.pittsburgh import parent, split, process


def assign(plan):
    keys = sorted((g for g in plan if plan[g] == "reserve"),
                  key=lambda g: hashlib.sha256(("joint-v1:" + g).encode()).digest())
    if len(keys) != 161:
        raise ValueError("Expected 161 reserved drives")
    return {g: "train" if i < 112 else "dev" if i < 129 else "test"
            for i, g in enumerate(keys)}


def main(path, mini, root):
    dest = root / "joint"
    dest.mkdir(exist_ok=True)
    logs = dest / "logs"
    logs.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        files = {Path(k).stem:k for k in z.namelist() if k.endswith(".db")}
        assert len(files) == sum(k.endswith(".db") for k in z.namelist()) == 1560
    with np.load(mini) as m:
        plan = split(files, set(m["parent"]))
        scenes, tokens = set(m["S"]), set(m["T"])
    assert plan == json.loads((root / "pittsburgh_split.json").read_text())["groups"]
    with np.load(root / "pittsburgh.npz") as old:
        scenes.update(old["S"])
        tokens.update(old["T"])
    assignment = assign(plan)
    manifest = json.dumps(assignment, sort_keys=True, indent=2)
    lock = dest / "split.json"
    if lock.exists() and lock.read_text() != manifest:
        raise ValueError("Changed split")
    lock.write_text(manifest)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part in ("train", "dev", "test"):
            names = sorted(n for n in files if assignment.get(parent(n)) == part)
            print(part, len(names), "logs", flush=True)
            jobs = [(path, files[n], logs) for n in names]
            for i, size in enumerate(pool.map(process, jobs), 1):
                if i % 100 == 0:
                    print(part,i,flush=True)
            chunks = []
            for n in names:
                with np.load(logs / (n + ".npz")) as d:
                    chunks.append(dict(d, parent=np.repeat(parent(n),len(d["T"]))))
            data = {k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
            del chunks
            assert set(data["parent"]) == {g for g in assignment if assignment[g]==part}
            assert len(set(data["T"])) == len(data["T"])
            assert tokens.isdisjoint(data["T"]) and scenes.isdisjoint(data["S"])
            tokens.update(data["T"])
            scenes.update(data["S"])
            print(part,len(data["T"]),len(set(data["S"])),flush=True)
            np.savez(dest / (part+".npz"), **data)
            del data
    (dest / "verified.sha256").write_text(hashlib.sha256(manifest.encode()).hexdigest())


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
