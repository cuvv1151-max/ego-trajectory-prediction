"""Split the 290 reserved Singapore drives for round 6.5 (docs/round65_plan.md).

    python -m experiments.round65_split

Reads drive names from the verified Singapore selection only; no log is opened. Ranks follow
the singapore-v1 hash order already stored in the selection. Writes the local lists and a
public record of their hashes once, and refuses to change either afterwards.
"""
import json
from pathlib import Path

from experiments.singapore_freeze import LOCAL, encode, sha, require
from experiments.singapore_prepare import checked_selection

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO/"results"/"round65_split.json"
SIZES = (("development", 100), ("holdout", 50))


def split(reserve):
    require(len(reserve) == len(set(reserve)) >= sum(n for _, n in SIZES), "Reserve too small")
    out, start = {}, 0
    for name, n in SIZES:
        out[name] = list(reserve[start:start+n])
        start += n
    out["untouched"] = list(reserve[start:])
    return out


def write_once(path, value):
    if path.exists():
        require(json.loads(path.read_text(encoding="utf-8")) == value, f"Frozen content changed: {path}")
    else:
        path.write_bytes(encode(value).encode("utf-8"))


def main():
    cfg, selection, exclusions = checked_selection()
    parts = split(selection["reserve"])
    require(set().union(*map(set, parts.values())).isdisjoint(selection["chosen"]), "Overlap with round 6b")
    require(set().union(*map(set, parts.values())).isdisjoint(exclusions["parent"]), "Overlap with prior data")
    write_once(LOCAL/"round65_split.json", parts)
    record = dict(plan="docs/round65_plan.md", selection_sha256=sha(encode(selection).encode()),
                  counts={k: len(v) for k, v in parts.items()},
                  sha256={k: sha(encode(v).encode()) for k, v in parts.items()})
    write_once(PUBLIC, record)
    print(record["counts"])
    print("Commit and push results/round65_split.json before reading any reserved drive")


if __name__ == "__main__":
    main()
