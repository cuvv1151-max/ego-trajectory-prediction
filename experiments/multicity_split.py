"""Deterministic drive partition with the prior Boston evaluation excluded."""
import json
import hashlib
import sys
import zipfile
from pathlib import Path
import numpy as np
from experiments.prepare_boston import ROOT as OLD, OUT, parent, prepare, select

ROOT = OUT/"multicity"
TRAIN = tuple(f"train{i}" for i in range(4))
TEST = ("test0","test1")


def assign(eligible):
    ids = sorted(set(eligible),key=lambda s:hashlib.sha256(("multicity-v1:"+s).encode()).digest())
    if len(ids)!=200:
        raise ValueError("Expected 200 unused drives")
    return {**{name:ids[30*i:30*i+30] for i,name in enumerate(TRAIN)},
            "dev":ids[120:150],"test0":ids[150:175],"test1":ids[175:]}


def split():
    return json.loads((ROOT/"split.json").read_text())


def digest():
    return hashlib.sha256((ROOT/"split.json").read_bytes()).hexdigest()


def lock(path,mini):
    ROOT.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names = [k for k in z.namelist() if k.endswith(".db")]
    previous = json.loads((OLD/"plan.json").read_text())["drives"]
    excluded = {parent(p) for p in mini.rglob("*.db")}
    excluded.update(json.loads((OUT.parent/"pittsburgh_split.json").read_text())["groups"])
    assert previous==select(names,excluded)
    plan = assign(set(map(parent,names))-excluded-set(previous))
    dst = ROOT/"split.json"
    if dst.exists() and split()!=plan:
        raise ValueError("Locked split changed")
    dst.write_text(json.dumps(plan,sort_keys=True,indent=2))
    print(digest(),{k:len(v) for k,v in plan.items()})


def load(part):
    with np.load(ROOT/part/"replay.npz") as z:
        d = dict(z)
    assert set(d["parent"])==set(split()[part])
    return d


def audit(parts):
    seen = {k:set() for k in ("T","S","parent")}
    rows = []
    for part in ("previous",*parts):
        folder = OLD if part=="previous" else ROOT/part
        with np.load(folder/"replay.npz") as z:
            for k in seen:
                ids = set(z[k])
                assert ids.isdisjoint(seen[k])
                seen[k].update(ids)
            if part!="previous":
                assert set(z["parent"])==set(split()[part])
                rows.append([part,len(set(z["parent"])),int(z["total"]),len(z["idx"])])
    return rows


if __name__=="__main__":
    part,path,mini = sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3])
    if part=="lock":
        lock(path,mini)
    else:
        if part in TEST:
            assert json.loads((ROOT/"choice.json").read_text())["split"]==digest()
        prepare(path,mini,ROOT/part,split()[part])
