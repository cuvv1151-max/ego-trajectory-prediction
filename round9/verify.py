"""Audit round 9 from git history alone, as experiments/verify_locks.py does for rounds 6a to 8.

    python -m round9.verify

That script is itself covered by the round 9 lock, so this one calls it from outside. No data, models or maps needed.
"""
import sys
from unittest import mock

from experiments import verify_locks as locks

ROUND = ("9", "results/round9_lock.json",
         ("docs/round9_plan.md", "results/round9_selection.json", "results/round9_split.json",
          "results/round9_lock.json", "results/round9_test_ingest.json", "results/round9_decision.csv"))


def fingerprints(lock):
    """Every repository file whose text the lock hashed. Its "protocol" holds rules, not a file as in round 6a."""
    return {**lock["code"], **lock["records"]}


def audit(root=locks.REPO):
    with mock.patch.object(locks, "fingerprints", fingerprints):
        return locks.audit(root, (ROUND,))


if __name__ == "__main__":
    ok, lines = audit()
    print("\n".join(lines))
    sys.exit(not ok)
