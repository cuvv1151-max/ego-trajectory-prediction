"""Audit the pre-registered confirmations from git history alone. No data, models or maps needed.

    python -m experiments.verify_locks

For each confirmation round:

1. Order: the plan, selection, ingestion, lock and decision records first appear in commits in
   the registered order, each one strictly after the previous one.
2. Fingerprints: every code file and protocol text that the lock hashed matches the file as it
   was committed together with the lock, and the lock itself has not been edited since.
3. Drift: which of those files differ in the working tree today. This is reported, not failed:
   the lock commit is what was tested.

Exits with status 1 if an order or fingerprint check fails. Without full git history (a shallow
clone or a source download) only the drift check runs; `git fetch --unshallow` restores it.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# (round, lock, records in their registered order). Round 6b ingested its drives before the
# lock (docs/singapore.md); later rounds refuse to ingest until the public lock exists.
ROUNDS = (
    ("6a", "results/round6_lock.json",
     ("docs/round6_protocol.md", "results/round6_lock.json", "results/round6_decision.csv")),
    ("6b", "results/singapore_lock.json",
     ("docs/singapore.md", "results/singapore_amendment.json", "results/singapore_ingest.json",
      "results/singapore_lock.json", "results/singapore_decision.csv")),
    ("6.5", "results/round65_lock.json",
     ("docs/round65_plan.md", "results/round65_selection.json", "results/round65_lock.json",
      "results/round65_holdout_ingest.json", "results/round65_confirm_decision.csv")),
    ("7", "results/round7_lock.json",
     ("docs/round7_plan.md", "results/round7_selection.json", "results/round7_lock.json",
      "results/round7_test_ingest.json", "results/round7_confirm_decision.csv")),
    ("8", "results/round8_lock.json",
     ("docs/round8_plan.md", "results/round8_selection.json", "results/round8_lock.json",
      "results/round8_test_ingest.json", "results/round8_confirm_decision.csv")),
)


def text_hash(data):
    """Same rule as the locks: SHA-256 with Windows line endings normalised."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def fingerprints(lock):
    """Every repository file whose text the lock hashed: code closure, protocol texts."""
    out = dict(lock.get("code", {}))
    out.update(lock.get("texts", {}))
    if "protocol" in lock:  # round 6a stored its single protocol under its own key
        out["docs/round6_protocol.md"] = lock["protocol"]
    return out


def git(root, *args):
    run = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    return run.stdout if run.returncode == 0 else None


def history(root):
    """True when the full history is available."""
    shallow = git(root, "rev-parse", "--is-shallow-repository")
    return shallow is not None and shallow.strip() == b"false"


def added(root, path):
    """The commit that first added path, or None."""
    out = git(root, "log", "--topo-order", "--diff-filter=A", "--format=%H", "--", path)
    commits = out.decode().split() if out else []
    return commits[-1] if commits else None


def order(root, records):
    """Commits of the records, and the problems with their order."""
    commits, problems = [added(root, r) for r in records], []
    for r, c in zip(records, commits):
        if c is None:
            problems.append(f"{r} is not in the history")
    for (a, ca), (b, cb) in zip(zip(records, commits), zip(records[1:], commits[1:])):
        if ca and cb and (ca == cb or git(root, "merge-base", "--is-ancestor", ca, cb) is None):
            problems.append(f"{b} was not committed after {a}")
    return commits, problems


def at_lock(root, lock_path, commit):
    """Fingerprint mismatches in the tree committed with the lock."""
    locked = git(root, "show", f"{commit}:{lock_path}")
    current = (Path(root)/lock_path).read_bytes()
    problems = [] if locked is not None and text_hash(locked) == text_hash(current) else [
        f"{lock_path} was edited after its lock commit"]
    for path, digest in sorted(fingerprints(json.loads(current)).items()):
        data = git(root, "show", f"{commit}:{path}")
        if data is None:
            problems.append(f"{path} is missing from the lock commit")
        elif text_hash(data) != digest:
            problems.append(f"{path} differs from its fingerprint at the lock commit")
    return problems


def drift(root, lock_path):
    """Files that the lock hashed and that differ in the working tree today."""
    lock = json.loads((Path(root)/lock_path).read_text(encoding="utf-8"))
    out = []
    for path, digest in sorted(fingerprints(lock).items()):
        file = Path(root)/path
        if not file.is_file() or text_hash(file.read_bytes()) != digest:
            out.append(path)
    return out


def audit(root=REPO, rounds=ROUNDS):
    full, failed, lines = history(root), False, []
    if not full:
        lines.append("No full git history: order and fingerprint checks skipped "
                     "(git fetch --unshallow restores them).")
    for name, lock_path, records in rounds:
        count = len(fingerprints(json.loads((Path(root)/lock_path).read_text(encoding="utf-8"))))
        lines.append(f"Round {name}  ({lock_path}, {count} fingerprints)")
        if full:
            commits, problems = order(root, records)
            lock_commit = commits[records.index(lock_path)]
            if lock_commit:
                problems += at_lock(root, lock_path, lock_commit)
            chain = " -> ".join(f"{Path(r).name} {c[:7] if c else '?'}" for r, c in zip(records, commits))
            lines.append(f"  order        {chain}")
            lines.append("  fingerprints " + ("all match at the lock commit" if not problems else "FAILED"))
            lines += [f"    {p}" for p in problems]
            failed |= bool(problems)
        changed = drift(root, lock_path)
        lines.append("  drift        " + (f"{len(changed)} changed since the lock: " + ", ".join(changed)
                                         if changed else "none"))
    lines.append("FAILED" if failed else ("All checks passed." if full else "Drift check done."))
    return not failed, lines


def main():
    ok, lines = audit()
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
