"""Round 9 name-only reconciliation and publication-gated split."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from tools import round9_inventory as inv

ROOT = inv.ROOT
require = inv.require
SPLIT = "results/round9_split.json"
AMEND = ["docs/round9_amendment01.md", "results/round9_inventory.json",
         "tools/round9_inventory.py", "tests/test_round9_inventory.py"]
SALT = "ego-r9-vegas-v1:"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(path):
    return inv.digest((ROOT/path).read_bytes().replace(b"\r\n", b"\n"))


def published(paths):
    require(git("remote", "get-url", "origin").decode().strip().removesuffix(".git") ==
            "https://github.com/cuvv1151-max/ego-trajectory-prediction", "Wrong origin")
    tip = git("ls-remote", "origin", "refs/heads/main").decode().split()[0]
    for path in paths:
        require(git("show", tip+":"+path).replace(b"\r\n", b"\n") ==
                (ROOT/path).read_bytes().replace(b"\r\n", b"\n"), "Unpublished "+path)
    return tip


def read(p):
    return json.loads((ROOT/p).read_bytes())


def history(mini):
    evidence = {}

    def manifest(p):
        evidence[str(p) if not isinstance(p, Path) else p.name] = sha(p)
        return read(p)

    inv0 = read(AMEND[1])
    overlap = set(inv0["excluded"])
    mini_roles = {}
    for filename in ("nuplan_split.json", "gate_split.json"):
        data = manifest(mini/filename)
        require(inv.name_hash([n+".db" for n in data]) == inv0["overlaps"]["mini"]["names_sha256"],
                "Mini file drift")
        groups = {}
        for name, meta in data.items():
            key = meta["parent"]
            require(inv.parent(name+".db") == key, "Mini parent mismatch")
            if key in overlap:
                require(meta["city"] == "las_vegas", "Mini city mismatch")
                require(groups.setdefault(key, meta["partition"]) == meta["partition"], "Mixed roles")
        require(set(groups) == overlap, "Unresolved Mini overlap")
        mini_roles[filename] = groups

    pit = manifest("artifacts/pittsburgh_split.json")["groups"]
    joint = manifest("artifacts/joint/split.json")
    boston = manifest("artifacts/joint/multicity/split.json")
    early = manifest("artifacts/joint/boston/plan.json")["drives"]
    sg = manifest("artifacts/joint/singapore/selection.json")
    later = manifest("artifacts/joint/singapore/round65_split.json")
    last = manifest("artifacts/joint/singapore/round7_split.json")
    require(set(joint) <= set(pit), "Unknown Pittsburgh parent")
    require(set(sg["reserve"]) == set(sum(later.values(), [])) and
            set(later["untouched"]) == set(sum(last.values(), [])), "Singapore split mismatch")
    previous = set(pit) | set(early) | set(sum(boston.values(), [])) | set(sg["chosen"]+sg["reserve"])
    expected = {"boston": boston["dev"], "singapore": later["development"]}
    for i in range(4):
        expected[f"train{i}"] = boston[f"train{i}"]
        expected[f"pit{i}"] = manifest(f"artifacts/v2/pittsburgh/pit{i}/plan.json")["drives"]
    require(set(sum([expected[f"pit{i}"] for i in range(4)], [])) ==
            {k for k, v in joint.items() if v == "train"}, "Pittsburgh mismatch")
    seen = set()
    caches = {}
    for label, drives in expected.items():
        with np.load(ROOT/f"artifacts/v2/samples_{label}.npz") as z:
            parents = z["parent"].astype(str).tolist()
        require(set(parents) == set(drives) and not seen.intersection(drives), "Cache mismatch "+label)
        seen.update(drives)
        caches[label] = dict(count=len(drives), names_sha256=inv.name_hash(drives))
    parts = read("artifacts/v2/round9_directory.json")
    vegas = {inv.parent(row["path"]) for part in parts for row in part["databases"]}
    require(not vegas.intersection(previous | seen), "Unexpected prior use")
    return dict(mini=mini_roles, manifests=evidence, caches=caches,
                non_mini_parents=len(previous), previously_seen_city=True)


def rank(parts, audit):
    names = [Path(r["path"]).name for p in parts for r in p["databases"]]
    require(len(names) == len(set(names)) and inv.name_hash(names) == audit["names_sha256"], "Names drift")
    all_drives = set(map(inv.parent, names))
    excluded = set(audit["excluded"])
    require(excluded <= all_drives and len(all_drives-excluded) >= 110, "Invalid exclusions or count")
    order = sorted(all_drives-excluded, key=lambda p: (inv.digest((SALT+p).encode()), p))
    return dict(integration=order[:10], test=order[10:110], reserve=order[110:], excluded=sorted(excluded))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("base", type=Path)
    cli.add_argument("mini", type=Path)
    cli.add_argument("--publishable", action="store_true")
    args = cli.parse_args()
    if args.publishable:
        tip = published(AMEND + ["docs/round9_plan.md", "results/round9_prelock.json",
                                 "results/round9_selection.json"])
        inv.scan()
    inv.audit(args.base)
    prior = history(args.mini.resolve())
    print("Historical non-Mini parents", prior["non_mini_parents"], "v2 caches", len(prior["caches"]))
    if not args.publishable:
        return
    inventory = read(AMEND[1])
    groups = rank(read("artifacts/v2/round9_directory.json"), inventory)
    record = dict(public_ancestor=git("log", "-1", "--format=%H", tip, "--", *AMEND).decode().strip(),
                  salt=SALT, assignments=groups, evidence=prior, inventory=inventory,
                  fingerprints={p: sha(p) for p in AMEND+["tools/round9_split.py", "results/round9_prelock.json",
                                                          "docs/round9_plan.md", "results/round9_selection.json"]})
    path = ROOT/SPLIT
    if path.exists():
        require(read(SPLIT) == record, "Split drift")
    else:
        with path.open("x", encoding="utf8", newline="\n") as out:
            json.dump(record, out, indent=2, sort_keys=True)
            out.write("\n")
    print({k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
