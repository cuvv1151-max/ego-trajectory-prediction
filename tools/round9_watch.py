"""Observe integration downloads locally. Validate only once the exact set is present."""
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import traceback

from tools.round9_split import read, SPLIT, ROOT, require
from tools.round9_integration import integration

BASE = ROOT / "artifacts/v2"


def progress(folder, expected):
    finished = {f.name for f in folder.glob("*.db")}
    require(finished <= expected, "Unexpected file in integration directory")
    files = [*folder.glob("*.db"), *folder.glob("*.db.partial")]
    size = 0
    for f in files:
        try:
            size += f.stat().st_size
        except FileNotFoundError:
            pass
    return dict(complete=len(finished), expected=len(expected), written_bytes=size)


def observe(map_path):
    rows = integration(read("artifacts/v2/round9_directory.json"), read(SPLIT))
    expected = {Path(r["path"]).name for _, r in rows}
    log = BASE / "round9_progress.jsonl"
    last = None
    changed = time.monotonic()

    def record(status, **info):
        entry = dict(time=datetime.now().isoformat(timespec="seconds"), status=status, **info)
        with log.open("a", encoding="utf8") as f:
            print(json.dumps(entry), file=f)

    try:
        while True:
            state = progress(BASE/"vegas_int", expected)
            if state != last:
                record("downloading", **state)
                changed = time.monotonic()
                last = state
            if state["complete"] == len(expected):
                record("checking", **state)
                from tools.round9_check import run
                run(map_path)
                record("checked", **state)
                return
            require(time.monotonic()-changed < 7200, "No local progress for two hours")
            time.sleep(60)
    except Exception:
        record("error", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    observe(Path(sys.argv[1]))
