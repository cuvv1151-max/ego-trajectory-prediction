"""The new Las Vegas drives of V7: which ones, their download and their preparation (v7/plan.md).

    python -m v7.drives            # number, size and free disk space; downloads and opens nothing
    python -m v7.drives MAP        # downloads and prepares them; run it again to continue after a stop

Round 9's split ranked every eligible drive before any Las Vegas log was read. V7 takes the next ones of
its reserve, in that order. Reader, checks and clip builder are round 9's (tools/round9_ingest.py), and so
are the ranges and the checkpoint files of the transport (transport/round9_prefetch.py). New here is only
that twelve databases come at a time while another process prepares the drives that are complete.
"""
import contextlib
import errno
import json
import multiprocessing
import os
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, ThreadPoolExecutor, wait
from http.client import HTTPException
from pathlib import Path

import numpy as np

from src.datasets.route import read_groups
from src.datasets.scene_context import MapIndex
from tools import round9_batch as batch, round9_ingest as ingest, round9_lock as lock, round9_map as vegas
from tools.round9_split import ROOT, SPLIT, inv, read, require, sha
from transport import round9_prefetch as prefetch
from v7 import freeze

COUNT = 50
OUT = ROOT/"artifacts/v7/vegas"
MANIFEST = "results/v7_ingest.json"
WORKERS = 12
AHEAD = 30e9  # compressed bytes that may wait for their preparation
SPARE = 20e9  # bytes of disk to leave free
PAUSE = 60  # seconds before a failed download is tried again
OFFLINE = 600  # tries before giving up


def chosen():
    """The next drives of round 9's reserve, in registered order."""
    return read(SPLIT)["assignments"]["reserve"][:COUNT]


def plan(parts, names=None):
    """The drives with the (archive, database) pairs of each, sorted as round 9's reader sorts them."""
    rows = {}
    for part in parts:
        for row in part["databases"]:
            rows.setdefault(inv.parent(row["path"]), []).append((part, row))
    return [(d, sorted(rows[d], key=lambda pair: pair[1]["path"])) for d in names or chosen()]


def packed(pairs):
    return sum(row["packed"] for _, row in pairs)


def stay_awake():
    """Ask Windows not to sleep while this process runs. Closing the lid still sends it to sleep."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def bring(part, row, folder, stop):
    """Every range of one database, however often the network fails."""
    for _ in range(OFFLINE):
        if stop.is_set():
            return 0
        try:
            prefetch.prefetch(part, row, stop.is_set, folder)
            return row["packed"]
        except (OSError, HTTPException) as reason:  # also what urllib and ssl raise
            if getattr(reason, "code", 500) not in (429, 500, 502, 503, 504) or getattr(reason, "errno", 0) == errno.ENOSPC:
                raise
        stop.wait(PAUSE)
    raise SystemExit("No network for too long; run the same command again")


CONTEXT = {}


def prepare(drive, pairs, map_path, key, out):
    """Round 9's reader on the downloaded ranges of one drive: checks, clips, traffic lights and routes."""
    if map_path not in CONTEXT:
        layers, groups = vegas.read_map(Path(map_path)), read_groups(Path(map_path))
        CONTEXT[map_path] = layers, groups, MapIndex.build(layers[0], groups)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        record = batch.bind(ingest.drive_cache, OUT=out)(drive, pairs, CONTEXT[map_path], key)
    return dict(parent=drive, clips=record["clips"], scenes=record["scenes"], databases=len(record["databases"]),
                hashes=record["hashes"])


class Progress:
    """Prints once a minute what has arrived, so that a slow line does not look like a stopped program."""

    def __init__(self, total, drives):
        self.total, self.drives, self.arrived, self.ready = total, drives, [], 0
        self.start, self.over = time.time(), threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.over.wait(60):
            self.print()

    def print(self):
        here = sum(self.arrived)
        rate = here/max(time.time()-self.start, 1)
        left = f"about {(self.total-here)/rate/60:.0f} min to go" if rate else "waiting for the network"
        print(f"{time.strftime('%H:%M')}  {here/1e9:.1f} of {self.total/1e9:.1f} GB, {rate/1e6:.1f} MB/s, "
              f"{self.ready} of {self.drives} drives ready, {left}", flush=True)


def fetch_all(drives, map_path, key, out=OUT, workers=WORKERS, ahead=AHEAD, make=prepare):
    """Records of all drives in order. Downloads run in threads while a second process prepares."""
    folder = out/"chunks"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(d, pairs) for d, pairs in drives if not (out/d).is_dir()]
    stop, progress = threading.Event(), Progress(sum(packed(p) for _, p in todo), len(drives))
    progress.ready = len(drives)-len(todo)
    records = {}
    fresh = multiprocessing.get_context("spawn")  # as Windows does it; a forked copy of the threads would be unsafe
    with batch.exclusive(out/"fetch.lock"), ThreadPoolExecutor(workers) as net, ProcessPoolExecutor(1, fresh) as other:
        progress.thread.start()
        try:
            coming, k = {}, 0
            for i, (drive, pairs) in enumerate(todo):
                while k < len(todo) and (k <= i or sum(packed(p) for _, p in todo[i:k+1]) <= ahead):
                    jobs = [net.submit(bring, *pair, folder, stop) for pair in todo[k][1]]
                    for job in jobs:
                        job.add_done_callback(lambda j: j.exception() or progress.arrived.append(j.result()))
                    coming[todo[k][0]] = jobs
                    k += 1
                done, _ = wait(coming.pop(drive), return_when=FIRST_EXCEPTION)
                for job in done:
                    job.result()
                records[drive] = other.submit(make, drive, pairs, str(map_path), key, out).result()
                progress.ready += 1
            for drive, pairs in drives:
                if drive not in records:  # finished by an earlier call; the reader checks its files again
                    records[drive] = other.submit(make, drive, pairs, str(map_path), key, out).result()
        finally:
            stop.set()
            progress.over.set()
    return [records[d] for d, _ in drives]


def directory():
    """Names, sizes and places of all databases, as round 9 recorded them; the archives must be unchanged."""
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        batch.retry(inv.scan)
    require(sha(lock.DIR) == read(lock.LOCK)["inventory_sha256"], "Directory drift")
    return read(lock.DIR)


def room(out=OUT):
    """Bytes of disk for this work: what is free, and what an interrupted download has already taken."""
    out.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(out).free+sum(p.stat().st_size for p in (out/"chunks").rglob("*") if p.is_file())


def fetch(map_path):
    key = freeze.ready(map_path)
    stay_awake()
    space = room()
    require(space > SPARE+15e9, f"Only {space/1e9:.0f} GB of disk; at least {(SPARE+15e9)/1e9:.0f} GB are needed")
    drives = plan(directory())
    print(f"{len(drives)} drives, {sum(packed(p) for _, p in drives)/1e9:.1f} GB; one line a minute from here on", flush=True)
    records = fetch_all(drives, map_path, key, ahead=min(AHEAD, space-SPARE-10e9))
    seen = {"S": set(), "T": set()}
    for record in records:
        d = load(record)
        for field, prior in seen.items():
            ids = set(d[field].tolist())
            require(len(ids) == record["clips"] and not ids & prior, "Duplicate clip")
            prior.update(ids)
    result = dict(freeze=key, drives=records, clips=len(seen["T"]), scenes=sum(r["scenes"] for r in records))
    text = json.dumps(result, indent=1, sort_keys=True)+"\n"
    path = ROOT/MANIFEST
    require(not path.exists() or path.read_text(encoding="utf-8") == text, "The prepared drives differ from the manifest")
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(records)} drives, {result['clips']} clips ready", flush=True)


def load(record):
    with np.load(OUT/record["parent"]/"replay.npz") as z:
        return {k: z[k] for k in ("S", "T")}


def main(argv):
    if len(argv) > 1:
        raise SystemExit(__doc__)
    if argv:
        return fetch(Path(argv[0]))
    drives = plan(read(lock.DIR))
    left = [(d, p) for d, p in drives if not (OUT/d).is_dir()]
    print(f"{len(drives)} drives, {sum(len(p) for _, p in drives)} databases, {sum(packed(p) for _, p in drives)/1e9:.1f} GB; "
          f"{len(left)} drives and {sum(packed(p) for _, p in left)/1e9:.1f} GB to go; {room()/1e9:.0f} GB of disk to work with")


if __name__ == "__main__":
    main(sys.argv[1:])
