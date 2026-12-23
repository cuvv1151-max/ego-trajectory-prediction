"""Every measurement of deploy/plan.md, in order.

    python -m deploy.run MAP_BOSTON MAP_SINGAPORE

Checks that the plan and the code are those of results/deploy_freeze.json, exports the three models, builds the C++
planner, and then runs parity, latency, the timed loop, the replays and the report. Steps whose result file exists
are not repeated, so an interrupted run goes on where it stopped. `python -m deploy.run freeze` writes the freeze.
"""
import hashlib
import json
import sys
from pathlib import Path

from deploy.graph import REPO, SEEDS

FREEZE = REPO/"results/deploy_freeze.json"
HERE = REPO/"deploy"


def fingerprints():
    """SHA-256 of every file that decides a result, with line endings as in the repository."""
    files = [HERE/"plan.md", HERE/"requirements.txt", *sorted((HERE/"cpp").glob("*.*pp")),
             *(p for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_"))]
    digest = lambda p: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return {p.relative_to(REPO).as_posix(): digest(p) for p in files}


def main(boston, singapore):
    changed = {k for k, v in json.loads(FREEZE.read_text(encoding="utf-8")).items() ^ fingerprints().items()}
    if changed:
        raise SystemExit(f"Not as frozen: {', '.join(sorted(changed))}")
    from deploy import check, graph, native, replay, report
    graph.main(SEEDS)
    print("built", native.build(), flush=True)
    for step, name in ((check.parity, "deploy_parity.csv"), (check.latency, "deploy_latency.csv"),
                       (lambda: check.loop(boston), "deploy_loop.json")):
        if (check.RESULTS/name).exists():
            print(name, "is already there", flush=True)
        else:
            step()
    replay.main(boston, singapore)
    report.main()


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        FREEZE.write_text(json.dumps(fingerprints(), indent=2) + "\n", encoding="utf-8")
        print("wrote", FREEZE.relative_to(REPO))
    elif len(sys.argv) == 3:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
