"""Round 9 confirmation lock. No test download or SQLite log access."""
import argparse
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import sqlite3
import sys
import zlib

from experiments import round9_prelock as pre
from tools.round9_split import ROOT, SPLIT, git, read, require, sha, inv, published, rank

BASE = "07a44180a2bb284d11d16d37c4c711f7835c1a30"
LOCK = "results/round9_lock.json"
MAP = "results/round9_map_check.json"
CHECK = "results/round9_integration.json"
DIR = "artifacts/v2/round9_directory.json"
NEW = ["tools/round9_lock.py", "tools/round9_ingest.py", "tests/test_round9_lock.py",
       "docs/round9_lock.md"]


def runtime():
    import torch
    packages = "numpy scipy torch matplotlib PyYAML pillow sympy mpmath networkx filelock fsspec typing_extensions"
    return dict(python=sys.version, os=platform.platform(), architecture=platform.machine(),
                sqlite=sqlite3.sqlite_version, zlib=zlib.ZLIB_RUNTIME_VERSION,
                packages={p: version(p) for p in packages.split()}, torch=torch.__version__,
                device="cpu", timing_threads=2)


def validate(parts, split, report):
    audit = split["inventory"]
    require([{k: v for k, v in p.items() if k != "databases"} for p in parts] == audit["objects"],
            "Archive identity drift")
    groups = rank(parts, audit)
    require(groups == split["assignments"], "Rank drift")
    require([r["parent"] for r in report["drives"]] == groups["integration"], "Drive drift")
    for role in ("integration", "test"):
        rows = [(p["part"], r) for p in parts for r in p["databases"]
                if inv.parent(r["path"]) in groups[role]]
        expected = audit[role]
        require((len(rows), sum(r["packed"] for _, r in rows), sum(r["size"] for _, r in rows)) ==
                (expected["databases"], expected["packed"], expected["unpacked"]), "Capacity drift")
        if role == "integration":
            records = {(p, r["path"]): r for p, r in rows}
            for drive in report["drives"]:
                require(sum(d["anchors"] for d in drive["databases"]) == drive["anchors"], "Anchor drift")
                for d in drive["databases"]:
                    ref = records.pop((d["archive"], d["path"]), None)
                    require(ref and all(d[k] == v for k, v in ref.items()) and
                            d["parent"] == drive["parent"] == inv.parent(d["path"]) and
                            d["split"] == report["split"] and len(bytes.fromhex(d["sha256"])) == 32,
                            "Database drift")
            require(not records, "Incomplete integration")
    return {k: sum(d[k] for d in report["drives"]) for k in ("anchors", "lane_matches", "routes")}


def build(path):
    from tools.round9_map import check
    old = pre.prelock()
    require(old == read(pre.LOCK), "Prelock drift")
    split, report = read(SPLIT), read(CHECK)
    require(report["split"] == sha(SPLIT) and report["map_record"] == sha(MAP), "Report drift")
    require(check(path) == read(MAP), "Map drift")
    require(split["inventory"] == read("results/round9_inventory.json"), "Inventory drift")
    for p, h in split["fingerprints"].items():
        require(sha(p) == h, p)
    totals = validate(read(DIR), split, report)
    paths = git("ls-tree", "-r", "--name-only", BASE, "configs", "tools").decode().splitlines()
    paths = sorted(set(paths + [MAP, CHECK, SPLIT, pre.LOCK, "requirements.txt",
                                *split["fingerprints"], *old["texts"]]))
    for p in paths:
        require(pre.sha(p) == inv.digest(git("show", BASE+":"+p).replace(b"\r\n", b"\n")), p)
    require(not git("diff", "--name-only", BASE, "--", "src", "experiments"), "Source drift")
    for folder in ("src", "experiments", "tools"):
        unknown = {f.relative_to(ROOT).as_posix() for f in (ROOT/folder).rglob("*.py")} - (
            set(old["code"]) | set(paths) | set(NEW))
        require(not unknown, "Unexpected Python source "+str(unknown))
    return dict(base=BASE, runtime=runtime(), map=read(MAP), integration=totals,
                inventory_sha256=sha(DIR), test=split["inventory"]["test"],
                code=old["code"], files=old["files"], selection=pre.selection(),
                records={p: pre.sha(p) for p in paths+NEW},
                protocol=dict(seeds=[17,37,73], systems=["R0","R1","G","P"], seconds=6,
                              slow_mps=2/3, draws=16, diffusion_steps=10, resamples=5000,
                              bootstrap_seed=20261212, intervals=[.025,.975], order=["C1","C2","C3"],
                              pipeline="tools/round9_ingest.py", scoring_requires_public_ingest=True))


def verify_public():
    tip = published([LOCK, *NEW, CHECK, MAP, SPLIT])
    git("merge-base", "--is-ancestor", BASE, tip)
    require(not git("diff", "--name-only", BASE, tip, "--", "src", "experiments", "configs",
                    *[p for p in read(LOCK)["records"] if p not in NEW]), "Public inputs changed")
    return tip


def run(action, path):
    require(action in ("create", "check", "public"), "Unknown action")
    record = build(path)
    target = ROOT/LOCK
    if action == "create" and not target.exists():
        tip = published([CHECK, MAP, SPLIT])
        git("merge-base", "--is-ancestor", BASE, tip)
        with target.open("x", encoding="utf8", newline="\n") as out:
            json.dump(record, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
    require(target.exists() and record == read(LOCK), "Missing lock or drift")
    if action == "public":
        print("Published main", verify_public())
    print(action, LOCK, sha(LOCK))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["create","check","public"])
    cli.add_argument("map", type=Path)
    args = cli.parse_args()
    run(args.action, args.map)
