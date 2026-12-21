"""Copy top-level dataset archives to the data drive and verify them. Never deletes or overwrites.

    python storage/archive_copy.py plan      # list what would be copied; writes nothing
    python storage/archive_copy.py copy      # copy, hashing the source while reading it
    python storage/archive_copy.py verify    # re-read every target file and compare SHA-256
    python storage/archive_copy.py probe     # open each verified archive on the target and read its index

Defaults: E:\\nuscene -> F:\\ego_data\\nuscene and E:\\nuplan -> F:\\ego_data\\nuplan, top-level archives only
(subfolders such as data\\ and maps\\ stay where they are). Sources are opened read-only. A target file is
written as NAME.part and renamed only after its size and the source's size and mtime are rechecked. An
existing target without a matching record stops the run instead of being overwritten. Every step is
appended to TARGET\\manifest.jsonl; TARGET\\manifest.csv is a summary rebuilt after each command.
Standard library only.
"""
import argparse, csv, hashlib, json, os, queue, shutil, sys, tarfile, threading, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

ARCHIVES = ('.zip', '.tgz', '.tar', '.gz', '.7z')
DEFAULT_SOURCES = (('nuscene', Path(r'E:\nuscene')), ('nuplan', Path(r'E:\nuplan')))
DEFAULT_TARGET = Path(r'F:\ego_data')
CHUNK = 8 << 20
GIB = 1 << 30


class Stop(RuntimeError):
    """A condition under which nothing more should be written."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def candidates(sources):
    """Top-level archive files of each source, sorted by name. Folders and other files are ignored."""
    out = []
    for group, folder in sources:
        if not folder.is_dir():
            raise Stop(f'Source folder not found: {folder}')
        for p in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if p.is_file() and p.suffix.lower() in ARCHIVES:
                st = p.stat()
                out.append(dict(group=group, source=p, name=p.name, bytes=st.st_size, mtime_ns=st.st_mtime_ns))
    return out


def events(target):
    log = target / 'manifest.jsonl'
    if not log.exists():
        return []
    with log.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def record(root, /, **event):
    """Append one event to ROOT/manifest.jsonl and flush it to disk."""
    root.mkdir(parents=True, exist_ok=True)
    event['at'] = now()
    with (root / 'manifest.jsonl').open('a', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(event, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    return event


def state(target):
    """Latest copy, verification and probe per target file."""
    copied, verified, probed = {}, {}, {}
    for e in events(target):
        key = e.get('target')
        if e['event'] == 'copied':
            copied[key] = e
            verified.pop(key, None)
            probed.pop(key, None)
        elif e['event'] == 'verified':
            verified[key] = e
        elif e['event'] == 'probed':
            probed[key] = e
    return copied, verified, probed


def destination(target, item):
    return target / item['group'] / item['name']


def status(target, item, copied, verified):
    dest = destination(target, item)
    rec = copied.get(str(dest))
    if rec and rec['source'] == str(item['source']) and rec['bytes'] == item['bytes'] \
            and rec['mtime_ns'] == item['mtime_ns'] and dest.exists() and dest.stat().st_size == item['bytes']:
        v = verified.get(str(dest))
        return 'verified' if v and v['ok'] and v['sha256'] == rec['sha256'] else 'copied'
    if dest.exists():
        return 'conflict'
    return 'new'


def summary(target):
    copied, verified, probed = state(target)
    rows = []
    for key, c in sorted(copied.items()):
        v, p = verified.get(key), probed.get(key)
        rows.append(dict(target=key, source=c['source'], bytes=c['bytes'], sha256=c['sha256'],
                         copied_at=c['at'], copy_seconds=c['seconds'],
                         verified=None if v is None else v['ok'], verified_at=v and v['at'],
                         probe=p and p['detail'], probed_at=p and p['at']))
    if rows:
        with (target / 'manifest.csv').open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    return rows


def free_bytes(path):
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free


def copy_one(src, part, size, progress=None):
    """Stream src into part. The reader thread hashes while the main thread writes."""
    h = hashlib.sha256()
    q = queue.Queue(maxsize=8)
    failure = []

    def reader():
        try:
            with open(src, 'rb') as f:
                while True:
                    b = f.read(CHUNK)
                    h.update(b)
                    q.put(b)
                    if not b:
                        return
        except BaseException as e:      # hand the error to the writer
            failure.append(e)
            q.put(b'')

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    done, start, mark = 0, time.time(), 0
    with open(part, 'wb') as out:           # truncates a leftover .part from an interrupted run
        while True:
            b = q.get()
            if not b:
                break
            out.write(b)
            done += len(b)
            if progress and done - mark >= 2 * GIB:
                mark = done
                progress(done, size, time.time() - start)
        out.flush()
        os.fsync(out.fileno())
    t.join()
    if failure:
        raise failure[0]
    return h.hexdigest(), done, time.time() - start


def show(done, size, seconds):
    rate = done / max(seconds, 1e-9) / 1e6
    print(f'    {done / GIB:7.1f} / {size / GIB:.1f} GiB  {rate:6.0f} MB/s', flush=True)


def plan(sources, target, margin_gb, quiet=False):
    items = candidates(sources)
    copied, verified, _ = state(target)
    need = 0
    for it in items:
        it['status'] = status(target, it, copied, verified)
        if it['status'] == 'new':
            need += it['bytes']
        if not quiet:
            print(f"{it['status']:9} {it['bytes'] / 1e9:8.2f} GB  {it['source']}  ->  {destination(target, it)}")
    free = free_bytes(target)
    if not quiet:
        print(f'{len(items)} archives, {sum(i["bytes"] for i in items) / 1e9:.2f} GB in total, '
              f'{need / 1e9:.2f} GB still to copy, {free / 1e9:.1f} GB free on the target, '
              f'margin {margin_gb} GB')
    if any(it['status'] == 'conflict' for it in items):
        raise Stop('A target file exists without a matching manifest record. Nothing will be overwritten; '
                   'check it by hand.')
    if need + margin_gb * 1e9 > free:
        raise Stop('Not enough free space on the target.')
    return items


def copy(sources, target, margin_gb, free=free_bytes):
    items = plan(sources, target, margin_gb, quiet=True)
    todo = [it for it in items if it['status'] == 'new']
    print(f'{len(items) - len(todo)} already copied, {len(todo)} to copy', flush=True)
    for k, it in enumerate(todo, 1):
        dest = destination(target, it)
        if dest.exists():
            raise Stop(f'Refusing to overwrite {dest}')
        if it['bytes'] + margin_gb * 1e9 > free(target):
            raise Stop(f'Not enough free space for {it["name"]}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + '.part')
        print(f'[{k}/{len(todo)}] {it["source"]}  ({it["bytes"] / 1e9:.2f} GB)', flush=True)
        digest, done, seconds = copy_one(it['source'], part, it['bytes'], show)
        st = it['source'].stat()
        if (st.st_size, st.st_mtime_ns) != (it['bytes'], it['mtime_ns']) or done != it['bytes'] \
                or part.stat().st_size != it['bytes']:
            raise Stop(f'Source changed or short copy: {it["source"]}; {part} left for inspection')
        os.rename(part, dest)                # raises instead of replacing an existing file
        record(target, event='copied', source=str(it['source']), target=str(dest), bytes=it['bytes'],
               mtime_ns=it['mtime_ns'], sha256=digest, seconds=round(seconds, 1))
        print(f'    done in {seconds / 60:.1f} min, {it["bytes"] / max(seconds, 1e-9) / 1e6:.0f} MB/s, '
              f'sha256 {digest[:16]}…', flush=True)
    summary(target)
    print('Copy finished. Run verify, ideally after safely removing and re-plugging the drive.')


def sha256_file(path, progress=None):
    h, done, start, mark = hashlib.sha256(), 0, time.time(), 0
    size = path.stat().st_size
    with open(path, 'rb') as f:
        while b := f.read(CHUNK):
            h.update(b)
            done += len(b)
            if progress and done - mark >= 4 * GIB:
                mark = done
                progress(done, size, time.time() - start)
    return h.hexdigest()


def verify(target):
    copied, _, _ = state(target)
    if not copied:
        raise Stop('Nothing has been copied yet.')
    bad = 0
    for k, (key, rec) in enumerate(sorted(copied.items()), 1):
        dest = Path(key)
        print(f'[{k}/{len(copied)}] {dest}', flush=True)
        if not dest.exists():
            record(target, event='verified', target=key, ok=False, sha256=None, detail='missing')
            print('    MISSING', flush=True)
            bad += 1
            continue
        digest = sha256_file(dest, show)
        ok = digest == rec['sha256'] and dest.stat().st_size == rec['bytes']
        record(target, event='verified', target=key, ok=ok, sha256=digest, detail='' if ok else 'mismatch')
        print('    ok' if ok else f'    MISMATCH {digest[:16]}… expected {rec["sha256"][:16]}…', flush=True)
        bad += not ok
    summary(target)
    print(f'{len(copied) - bad}/{len(copied)} verified' + ('' if not bad else f', {bad} FAILED'))
    return bad == 0


def probe_one(path):
    """Read an archive's index from the target copy: zip central directory, first tar headers."""
    name = path.name.lower()
    if name.endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        return f'zip, {len(names)} entries, first {names[0] if names else "-"}'
    if name.endswith(('.tgz', '.tar.gz', '.tar')):
        first = []
        with tarfile.open(path, 'r|*') as t:
            for m in t:
                first.append(m.name)
                if len(first) == 3:
                    break
        return f'tar, first {"; ".join(first)}'
    return 'not probed (format)'


def probe(target):
    copied, verified, _ = state(target)
    done = failed = 0
    for key in sorted(copied):
        v = verified.get(key)
        if not (v and v['ok']):
            print(f'skip (not verified) {key}')
            continue
        try:
            detail = probe_one(Path(key))
            done += 1
        except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError) as e:
            detail = f'ERROR {type(e).__name__}: {e}'
            failed += 1
        record(target, event='probed', target=key, detail=detail)
        print(f'{key}\n    {detail}', flush=True)
    summary(target)
    print(f'{done} archives opened from the target' + (f', {failed} could not be read' if failed else ''))
    return failed == 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('plan', 'copy', 'verify', 'probe'))
    p.add_argument('--source', action='append', metavar='GROUP=FOLDER',
                   help='repeatable; default nuscene=E:\\nuscene and nuplan=E:\\nuplan')
    p.add_argument('--target', type=Path, default=DEFAULT_TARGET)
    p.add_argument('--margin-gb', type=float, default=20)
    a = p.parse_args(argv)
    sources = DEFAULT_SOURCES if not a.source else tuple(
        (s.split('=', 1)[0], Path(s.split('=', 1)[1])) for s in a.source)
    try:
        if a.command == 'plan':
            plan(sources, a.target, a.margin_gb)
        elif a.command == 'copy':
            copy(sources, a.target, a.margin_gb)
        elif a.command == 'verify':
            return 0 if verify(a.target) else 1
        else:
            return 0 if probe(a.target) else 1
    except Stop as e:
        print('STOPPED:', e, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
