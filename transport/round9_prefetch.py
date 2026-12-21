"""Round 9 amendment 02: parallel transport into the test ingest's checkpoint cache.

Transport only. For the test drives ahead of the one the ingest is working on, fetch the exact
compressed byte ranges that tools.round9_ingest will request, with the published inv.fetch
(HTTPS, exact 206 ranges, If-Match identity) and batch.retry, and store them in the published
checkpoint format (the 32-byte SHA-256 of the data, then the data) under
artifacts/v2/vegas_test/chunks/<database>/<key>. Nothing is decompressed, no database is opened
and nothing outside that cache is written. The frozen ingest is unchanged: it re-validates every
chunk, the ZIP local header, CRC32, sizes and its own digests, visits drives in registered order
and deletes each database's chunks after use.

    python -m transport.round9_prefetch [--workers 6] [--ahead-gb 30] [--floor-gb 30]

It lives outside src, experiments and tools because the Round 9 lock check refuses any unknown
Python source in those folders.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import threading
import time

from tools import round9_batch as batch, round9_lock as lock
from tools.round9_split import ROOT, SPLIT, inv, published, read, require, sha

OUT = ROOT/"artifacts/v2/vegas_test"
CACHE = OUT/"chunks"
DOC = "docs/round9_amendment02.md"
TOOL = "transport/round9_prefetch.py"
GB = 1_000_000_000


def plan(parts, split):
    """Test drives in registered order, each with its (part, row) pairs sorted as the ingest sorts them."""
    out = []
    for drive in split["assignments"]["test"]:
        pairs = [(p, r) for p in parts for r in p["databases"] if inv.parent(r["path"]) == drive]
        pairs.sort(key=lambda pair: pair[1]["path"])
        out.append((drive, pairs))
    require(sum(len(pairs) for _, pairs in out) == split["inventory"]["test"]["databases"], "Database count drift")
    return out


def complete(drive, out=None):
    return ((out or OUT)/drive).is_dir()


def current(drives, out=None):
    """Index of the first drive the ingest has not finished: the one it works on, or will start with."""
    for i, (drive, _) in enumerate(drives):
        if not complete(drive, out):
            return i
    return len(drives)


def fetched(folder, url, start, length, identity):
    """(data, fetched bytes) for one range, through the published checkpoint format.

    A valid cached range is read; otherwise it is fetched and stored under a private temporary
    name, then moved into place. If the ingest holds the file at that moment, the move is skipped:
    the ingest has the range already."""
    key = sha256(json.dumps([url, start, length, identity]).encode()).hexdigest()
    path = folder/key
    if path.exists():
        raw = path.read_bytes()
        if len(raw) == length+32 and sha256(raw[32:]).digest() == raw[:32]:
            return raw[32:], 0
    data, got = batch.retry(inv.fetch, url, start, length, identity)
    require(got == identity and len(data) == length, "Invalid checkpoint")
    temp = folder/f"{key}.{os.getpid()}.{threading.get_ident()}.prefetch"
    try:
        with temp.open("wb") as f:
            f.write(sha256(data).digest())
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.replace(temp, path)
        except PermissionError:
            pass
    finally:
        temp.unlink(missing_ok=True)
    return data, length


def ranges(part, row, header):
    """The ranges of tools.round9_integration.stream with chunk batch.BLOCK, after the 30-byte header."""
    start = row["header"]
    sig, _, flags, method, _, _, _, _, _, n, extra = struct.unpack("<4s5H3I2H", header)
    require(sig == b"PK\x03\x04" and method == row["method"] == 8 and n == len(row["path"].encode()),
            "Header mismatch")
    offset = start + 30 + n + extra
    require(offset + row["packed"] <= part["size"]-98-part["directory_bytes"], "Out of bounds")
    return [(start+30, n)] + [(offset+i, min(batch.BLOCK, row["packed"]-i)) for i in range(0, row["packed"], batch.BLOCK)]


def prefetch(part, row, stop, cache=None):
    """All ranges of one database, unless stop() turns true first. Returns fetched bytes."""
    folder = (cache or CACHE)/Path(row["path"]).name
    folder.mkdir(parents=True, exist_ok=True)
    url = inv.BASE + part["part"]
    identity = (part["size"], part["etag"], part["modified"])
    header, total = fetched(folder, url, row["header"], 30, identity)
    for start, length in ranges(part, row, header):
        if stop():
            break
        total += fetched(folder, url, start, length, identity)[1]
    return total


def run(workers=6, ahead=30*GB, floor=30*GB, drives=None, out=None, poll=5., report=60.):
    out = out or OUT
    if drives is None:
        published([lock.LOCK, SPLIT, DOC, TOOL])
        require(sha(lock.DIR) == read(lock.LOCK)["inventory_sha256"], "Directory drift")
        drives = plan(read(lock.DIR), read(SPLIT))
    cache = out/"chunks"
    cache.mkdir(parents=True, exist_ok=True)
    done_bytes = 0
    started = {}  # drive index -> packed bytes queued for it
    lock_path = cache/"prefetch.lock"
    with batch.exclusive(lock_path), ThreadPoolExecutor(workers) as pool:
        jobs = {}
        last, last_bytes, t0 = time.time(), 0, time.time()
        queue = [(i, part, row) for i, (_, pairs) in enumerate(drives) for part, row in pairs]
        k = 0
        while k < len(queue) or jobs:
            now = current(drives, out)
            if now == len(drives):
                break
            ahead_bytes = sum(b for i, b in started.items() if not complete(drives[i][0], out))
            while k < len(queue) and len(jobs) < workers:
                i, part, row = queue[k]
                if i <= now or complete(drives[i][0], out):
                    k += 1
                    continue
                if ahead_bytes + row["packed"] > ahead or shutil.disk_usage(cache).free < floor:
                    break
                stop = (lambda i=i: current(drives, out) >= i)
                jobs[pool.submit(prefetch, part, row, stop, cache)] = i
                started[i] = started.get(i, 0) + row["packed"]
                ahead_bytes += row["packed"]
                k += 1
            if jobs:
                finished, _ = wait(list(jobs), timeout=poll, return_when=FIRST_COMPLETED)
                for job in finished:
                    jobs.pop(job)
                    done_bytes += job.result()
            else:
                time.sleep(poll)
            if time.time() - last >= report:
                rate = (done_bytes-last_bytes)/(time.time()-last)/1e6
                frontier = max(started) + 1 if started else 0
                print(f"{datetime.now().isoformat(timespec='seconds')}  ingest {now}/{len(drives)} drives  "
                      f"prefetched up to drive {frontier}  {ahead_bytes/GB:.1f} GB ahead  {rate:.2f} MB/s  "
                      f"{done_bytes/GB:.1f} GB fetched  free {shutil.disk_usage(cache).free/GB:.0f} GB", flush=True)
                last, last_bytes = time.time(), done_bytes
        print(f"Prefetch finished: {done_bytes/GB:.1f} GB in {(time.time()-t0)/3600:.2f} h", flush=True)
    return done_bytes


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--ahead-gb", type=float, default=30.)
    cli.add_argument("--floor-gb", type=float, default=30.)
    a = cli.parse_args()
    require(1 <= a.workers <= 8 and a.floor_gb >= 20, "Use 1-8 workers and keep at least 20 GB free")
    sys.exit(0 if run(a.workers, a.ahead_gb*GB, a.floor_gb*GB) >= 0 else 1)
