"""Split the 140 untouched Singapore reserve drives for round 7 (docs/round7_plan.md).

    python -m experiments.round7_split

Reads drive names only. Checks the untouched list against its round 6.5 public hash, then
writes the local lists and a public record of their hashes once, refusing any later change.
"""
import json
from pathlib import Path

from experiments.round65_split import PUBLIC as ROUND65, write_once
from experiments.singapore_freeze import LOCAL, encode, sha, require

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO/"results"/"round7_split.json"
TEST = 70


def split(untouched):
    require(len(untouched) == len(set(untouched)) > TEST, "Untouched list too small")
    return dict(test=list(untouched[:TEST]), remainder=list(untouched[TEST:]))


def main():
    record = json.loads(ROUND65.read_text(encoding="utf-8"))
    local = json.loads((LOCAL/"round65_split.json").read_text(encoding="utf-8"))
    require(sha(encode(local["untouched"]).encode()) == record["sha256"]["untouched"],
            "Untouched list differs from the round 6.5 record")
    used = set(local["development"]) | set(local["holdout"])
    parts = split(local["untouched"])
    require(used.isdisjoint(parts["test"]) and used.isdisjoint(parts["remainder"]), "Overlap with round 6.5")
    write_once(LOCAL/"round7_split.json", parts)
    public = dict(plan="docs/round7_plan.md", untouched_sha256=record["sha256"]["untouched"],
                  counts={k: len(v) for k, v in parts.items()},
                  sha256={k: sha(encode(v).encode()) for k, v in parts.items()})
    write_once(PUBLIC, public)
    print(public["counts"])
    print("Commit and push results/round7_split.json before reading any round 7 test drive")


if __name__ == "__main__":
    main()
