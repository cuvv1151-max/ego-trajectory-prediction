"""Resumable local transport for the published Round 9 integration reader."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from http.client import IncompleteRead, RemoteDisconnected
import json
import os
from pathlib import Path
import shutil
import threading
import time
from types import FunctionType, SimpleNamespace
from urllib.error import HTTPError, URLError

from tools import round9_integration as reader
from tools.round9_split import read, sha, published, require, SPLIT, inv

BASE = inv.ROOT / "artifacts/v2"
FOLDER = BASE / "vegas_int"
CACHE = BASE / "round9_chunks"
BLOCK = 1 << 20


@contextmanager
def exclusive(path):
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def retry(fn, *args):
    for i in range(9):
        try:
            return fn(*args)
        except (URLError, TimeoutError, ConnectionError, RemoteDisconnected, IncompleteRead) as exc:
            if i == 8 or (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                raise
            print("Network retry", i+1, type(exc).__name__, flush=True)
            time.sleep(min(60, 2**i))


def checkpoint(folder, url, start, length, identity):
    key = sha256(json.dumps([url, start, length, identity]).encode()).hexdigest()
    path = folder/key
    if path.exists():
        raw = path.read_bytes()
        if len(raw) == length+32 and sha256(raw[32:]).digest() == raw[:32]:
            return raw[32:], identity
    data, got = retry(inv.fetch, url, start, length, identity)
    require(got == identity and len(data) == length, "Invalid checkpoint")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        f.write(sha256(data).digest())
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    return data, got


def bind(fn, **bindings):
    # Private transport per worker, preserving the published header/CRC/SHA checks.
    return FunctionType(fn.__code__, dict(fn.__globals__, **bindings), fn.__name__,
                        fn.__defaults__, fn.__closure__)


def download(part, row):
    name = Path(row["path"]).name
    cache = CACHE/name
    cache.mkdir(exist_ok=True)
    def fetch(*args):
        return checkpoint(cache, *args)
    stream = bind(reader.stream, inv=SimpleNamespace(fetch=fetch, BASE=inv.BASE))
    # Return the decompressed digest to the unmodified save routine.
    save = bind(reader.save, stream=lambda p, r, f: stream(p, r, f, BLOCK))
    partial = FOLDER/(name+".partial")
    if partial.exists():
        backup = CACHE/"interrupted"
        backup.mkdir(exist_ok=True)
        partial.rename(backup/(name+"."+str(time.time_ns())))
    save(FOLDER, part, row)
    for item in cache.iterdir():
        if len(item.name) == 64 and all(c in "0123456789abcdef" for c in item.name):
            item.unlink()
    print("Verified", name, flush=True)


def status(rows):
    done = packed = cached = 0
    for _, row in rows:
        name = Path(row["path"]).name
        if (FOLDER/name).exists() and (FOLDER/(name+".json")).exists():
            done += 1
            packed += row["packed"]
        elif (CACHE/name).is_dir():
            for f in (CACHE/name).glob("?"*64):
                try:
                    cached += max(0, f.stat().st_size-32)
                except FileNotFoundError:
                    pass
    total = sum(r["packed"] for _, r in rows)
    return dict(time=datetime.now().isoformat(timespec="seconds"), pid=os.getpid(),
                files=done, expected=len(rows), packed=packed, cached=cached, total=total,
                percent=round(100*(packed+cached)/total, 3))


def monitor(rows, stop):
    while True:
        state = status(rows)
        print(f"{state['time']}  {state['files']}/{len(rows)}  {state['percent']}%  "
              f"{(state['packed']+state['cached'])/1e6:.1f} MB incl. checkpoints", flush=True)
        with (BASE/"round9_download.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(state), file=f)
        if stop.wait(15):
            break


def main():
    CACHE.mkdir(exist_ok=True)
    FOLDER.mkdir(exist_ok=True)
    with exclusive(CACHE/"download.lock"):
        s = read(SPLIT)
        for p, h in s["fingerprints"].items():
            require(sha(p) == h, "Drift: "+p)
        print("Checking public split and ZIP identities", flush=True)
        published([SPLIT, *s["fingerprints"], "tools/round9_integration.py"])
        retry(inv.scan)
        rows = reader.integration(read("artifacts/v2/round9_directory.json"), s)
        rows.sort(key=lambda x: x[1]["packed"])
        stop = threading.Event()
        watcher = threading.Thread(target=monitor, args=(rows, stop), daemon=True)
        watcher.start()
        try:
            with ThreadPoolExecutor(6) as pool:
                jobs = [pool.submit(download, *pair) for pair in rows]
                try:
                    finished, _ = wait(jobs, return_when=FIRST_EXCEPTION)
                    for job in finished:
                        job.result()
                finally:
                    for job in jobs:
                        job.cancel()
        finally:
            stop.set()
            watcher.join()
        print(status(rows), flush=True)


if __name__ == "__main__":
    main()
