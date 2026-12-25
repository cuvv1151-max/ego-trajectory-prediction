"""What V7 fixed before any new log was opened, and the check that nothing has changed since (v7/plan.md).

    python -m v7.freeze           # writes results/v7_freeze.json, once, when development is over
    python -m v7.freeze check     # compares it with the files here

Round 9's lock already covers src/, experiments/, tools/, the trained weights and the map. The freeze adds the
files of V7 and the names of the new drives. `python -m v7.score check` asks for all of it, and for the freeze to
be on main, where its time can be seen. The download and the replays ask for that check to have passed.
"""
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from tools import round9_lock as lock, round9_map as vegas
from tools.round9_split import ROOT, SPLIT, published, read, require, sha

FREEZE = "results/v7_freeze.json"
CHECK = "results/v7_check.json"  # written by v7/score.py
FILES = ("v7/plan.md", "v7/__init__.py", "v7/traffic.py", "v7/loop.py", "v7/drives.py", "v7/score.py", "v7/freeze.py",
         "round9/__init__.py", "round9/score.py", "transport/round9_prefetch.py", SPLIT, lock.LOCK, lock.MAP)


def state():
    from v7 import drives, loop, score
    return dict(files={p: sha(p) for p in FILES}, drives=drives.chosen(),
                drivers={k: asdict(v) for k, v in loop.MODES.items() if v},
                rules=score.rules())


def write():
    path = ROOT/FREEZE
    require(not path.exists(), f"{FREEZE} exists; V7 is frozen once")
    path.write_text(json.dumps(state(), indent=1)+"\n", encoding="utf-8", newline="\n")
    print("Frozen", sha(FREEZE)[:12])


def check():
    """The frozen files are as they were; returns the fingerprint of the freeze."""
    require((ROOT/FREEZE).exists(), f"{FREEZE} is missing")
    frozen, now = read(FREEZE), json.loads(json.dumps(state()))
    changed = [f"{k}: {p}" for k in frozen for p in (sorted(p for p in {*frozen[k], *now[k]} if frozen[k].get(p) != now[k].get(p))
                                                    if isinstance(frozen[k], dict) else [""] if frozen[k] != now[k] else [])]
    require(not changed and frozen.keys() == now.keys(), "Changed since the freeze: "+", ".join(changed))
    return sha(FREEZE)


def round9():
    """The code and the weights that round 9 locked are still the same."""
    old = read(lock.LOCK)
    changed = [p for p, h in {**old["code"], **old["records"]}.items() if sha(p) != h]
    for p, h in old["files"].items():
        with (ROOT/p).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != h:
                changed.append(p)
    require(not changed, "Changed since round 9: "+", ".join(changed))


def public(tries=3):
    """The commit of main on GitHub that holds the freeze and the files as they are here."""
    for left in reversed(range(tries)):
        try:
            return published([FREEZE, *FILES])
        except ValueError as reason:
            raise SystemExit(f"Push the plan and the code to main first: {reason}")
        except subprocess.CalledProcessError:
            if left:
                time.sleep(20)
    raise SystemExit("GitHub does not answer, or main there is not known here; run `git fetch` and this command again")


def gate(map_path):
    """Refuses unless everything is as frozen; returns the fingerprint of the freeze."""
    key = check()
    round9()
    require(vegas.check(Path(map_path)) == read(lock.MAP), "Not the map of round 9")
    return key


def ready(map_path):
    """gate(), and the check of v7/score.py has passed with this freeze. Needs no network."""
    key = gate(map_path)
    done = read(CHECK) if (ROOT/CHECK).exists() else {}
    require(done.get("passed") and done.get("freeze") == key, "Run `python -m v7.score check MAP` first")
    return key


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        print("Unchanged", check()[:12])
    elif not sys.argv[1:]:
        write()
    else:
        raise SystemExit(__doc__)
