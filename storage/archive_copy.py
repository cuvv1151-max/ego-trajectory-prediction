"""Copy top-level dataset archives to the data drive and verify them. Never deletes or overwrites.

    python storage/archive_copy.py plan      # list what would be copied; writes nothing
    python storage/archive_copy.py copy      # copy, hashing the source while reading it
    python storage/archive_copy.py verify    # hash every source AND its target copy again, compare
    python storage/archive_copy.py probe     # open each verified archive on the target and read its index

Defaults: E:\\nuscene -> F:\\ego_data\\nuscene and E:\\nuplan -> F:\\ego_data\\nuplan, top-level archives only
(subfolders such as data\\ and maps\\ stay where they are). Sources are opened read-only. A target file is
written as NAME.part and renamed only after its size and the source's size and mtime are rechecked. An
existing target is never overwritten. verify does not trust any earlier record: it re-reads the source and
the target in parallel and compares the two SHA-256 values. The log lives on the local disk
(artifacts/storage/manifest.jsonl by default), not on the drive being checked; an older log found on the
target is read only to cross-check hashes. Standard library only.
"""
import argparse, csv, hashlib, json, os, queue, shutil, sys, tarfile, threading, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

ARCHIVES = ('.zip', '.tgz', '.tar', '.gz', '.7z')
DEFAULT_SOURCES = (('nuscene', Path(r'E:\nuscene')), ('nuplan', Path(r'E:\nuplan')))
DEFAULT_TARGET = Path(r'F:\ego_data')
DEFAULT_LOG = Path('artifacts/storage/manifest.jsonl')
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


def read_log(path):
    """Events from a JSON-lines log. Tolerates zeroed bytes and records run together;
    returns (events, number of unreadable characters)."""
    if not path.exists():
        return [], 0
    text = path.read_bytes().replace(b'\x00', b'\n').decode('utf8', errors='replace')
    dec, out, lost, i = json.JSONDecoder(), [], 0, 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        try:
            obj, j = dec.raw_decode(text, i)
            if isinstance(obj, dict) and 'event' in obj:
                out.append(obj)
            i = j
        except json.JSONDecodeError:
            nxt = text.find('{"event"', i + 1)
            nxt = len(text) if nxt < 0 else nxt
            lost += nxt - i
            i = nxt
    return out, lost


def record(log, /, **event):
    """Append one event to the local log and flush it to disk."""
    log.parent.mkdir(parents=True, exist_ok=True)
    event['at'] = now()
    with log.open('a', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(event, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    return event


def state(log):
    """Latest copy, verification and probe per target file."""
    copied, verified, probed = {}, {}, {}
    for e in read_log(log)[0]:
        key = e.get('target')
        if e['event'] == 'copied':
            copied[key] = e
            verified.pop(key, None)
            probed.pop(key, None)
        elif e['event'] == 'verified':
            verified[key] = e
            probed.pop(key, None)
        elif e['event'] == 'probed':
            probed[key] = e
    return copied, verified, probed


def destination(target, item):
    return target / item['group'] / item['name']


def same_source(rec, item):
    return bool(rec) and rec.get('source') == str(item['source']) and rec.get('bytes') == item['bytes'] \
        and rec.get('mtime_ns') == item['mtime_ns']


def status(target, item, copied, verified):
    """new, copied, verified, unrecorded (same size, never checked) or conflict (different size)."""
    dest = destination(target, item)
    if not dest.exists():
        return 'new'
    if dest.stat().st_size != item['bytes']:
        return 'conflict'
    v = verified.get(str(dest))
    if same_source(v, item) and v['ok']:
        return 'verified'
    if same_source(copied.get(str(dest)), item):
        return 'copied'
    return 'unrecorded'


def summary(log, target=None):
    copied, verified, probed = state(log)
    rows = []
    for key in sorted(set(copied) | set(verified)):
        c, v, p = copied.get(key), verified.get(key), probed.get(key)
        rows.append(dict(target=key, source=(v or c).get('source'), bytes=(v or c).get('bytes'),
                         sha256_at_copy=c and c['sha256'], copied_at=c and c['at'],
                         sha256_source=v and v.get('sha256_source'), sha256_target=v and v.get('sha256_target'),
                         verified=None if v is None else v['ok'], detail=v and v.get('detail'),
                         verified_at=v and v['at'], probe=p and p['detail'], probed_at=p and p['at']))
    if rows:
        for folder in [log.parent] + ([target] if target and target.exists() else []):
            try:
                with (folder / 'manifest.csv').open('w', newline='', encoding='utf8') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                    w.writeheader()
                    w.writerows(rows)
            except OSError as e:
                print(f'could not write {folder / "manifest.csv"}: {e}', flush=True)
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


def plan(sources, target, log, margin_gb, quiet=False):
    items = candidates(sources)
    copied, verified, _ = state(log)
    need = 0
    for it in items:
        it['status'] = status(target, it, copied, verified)
        if it['status'] == 'new':
            need += it['bytes']
        if not quiet:
            print(f"{it['status']:10} {it['bytes'] / 1e9:8.2f} GB  {it['source']}  ->  {destination(target, it)}")
    free = free_bytes(target)
    if not quiet:
        print(f'{len(items)} archives, {sum(i["bytes"] for i in items) / 1e9:.2f} GB in total, '
              f'{need / 1e9:.2f} GB still to copy, {free / 1e9:.1f} GB free on the target, '
              f'margin {margin_gb} GB, log {log}')
    return items, need, free


def copy(sources, target, log, margin_gb, free=free_bytes):
    items, need, _ = plan(sources, target, log, margin_gb, quiet=True)
    blocked = [it for it in items if it['status'] in ('conflict', 'unrecorded')]
    if blocked:
        raise Stop('Target files exist without a matching copy record; nothing is overwritten. Run verify first: '
                   + ', '.join(it['name'] for it in blocked))
    if need + margin_gb * 1e9 > free(target):
        raise Stop('Not enough free space on the target.')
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
        record(log, event='copied', source=str(it['source']), target=str(dest), bytes=it['bytes'],
               mtime_ns=it['mtime_ns'], sha256=digest, seconds=round(seconds, 1))
        print(f'    done in {seconds / 60:.1f} min, {it["bytes"] / max(seconds, 1e-9) / 1e6:.0f} MB/s, '
              f'sha256 {digest[:16]}…', flush=True)
    summary(log, target)
    print('Copy finished. Run verify, ideally after safely removing and re-plugging the drive.')


def sha256_file(path, progress=None, label=''):
    h, done, start, mark = hashlib.sha256(), 0, time.time(), 0
    size = path.stat().st_size
    with open(path, 'rb') as f:
        while b := f.read(CHUNK):
            h.update(b)
            done += len(b)
            if progress and done - mark >= 4 * GIB:
                mark = done
                progress(done, size, time.time() - start, label)
    return h.hexdigest(), time.time() - start


def show_read(done, size, seconds, label):
    print(f'    {label:6} {done / GIB:7.1f} / {size / GIB:.1f} GiB  {done / max(seconds, 1e-9) / 1e6:6.0f} MB/s',
          flush=True)


def both(src, dest, progress=None):
    """Hash source and target at the same time; they sit on different drives."""
    out = {}

    def run(key, path):
        try:
            out[key] = sha256_file(path, progress, key)
        except OSError as e:
            out[key] = e
    threads = [threading.Thread(target=run, args=('source', src)), threading.Thread(target=run, args=('target', dest))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out['source'], out['target']


def legacy_hashes(target):
    """Full hashes that survive in an older log kept on the target drive (read only)."""
    found, lost = read_log(target / 'manifest.jsonl')
    return {e['target']: e['sha256'] for e in found
            if e.get('event') == 'copied' and len(e.get('sha256') or '') == 64}, lost


def verify(sources, target, log):
    items = candidates(sources)
    copied, _, _ = state(log)
    legacy, lost = legacy_hashes(target)
    if lost:
        print(f'The older log on the target has {lost} unreadable characters; '
              f'{len(legacy)} surviving hashes are used only as a cross-check.')
    bad = 0
    for k, it in enumerate(items, 1):
        dest = destination(target, it)
        key = str(dest)
        print(f'[{k}/{len(items)}] {it["source"]}  <->  {dest}', flush=True)
        base = dict(event='verified', source=str(it['source']), target=key, bytes=it['bytes'],
                    mtime_ns=it['mtime_ns'])
        if not dest.exists() or dest.stat().st_size != it['bytes']:
            detail = 'missing' if not dest.exists() else 'size differs'
            record(log, **base, ok=False, sha256_source=None, sha256_target=None, detail=detail)
            print('    ' + detail.upper(), flush=True)
            bad += 1
            continue
        start = time.time()
        s, t = both(it['source'], dest, show_read)
        if isinstance(s, Exception) or isinstance(t, Exception):
            detail = f'read error: {s if isinstance(s, Exception) else t}'
            record(log, **base, ok=False, sha256_source=None, sha256_target=None, detail=detail)
            print('    ' + detail, flush=True)
            bad += 1
            continue
        (hs, ts), (ht, tt) = s, t
        st = it['source'].stat()
        earlier = [x for x in ((copied.get(key) or {}).get('sha256'), legacy.get(key)) if x]
        if (st.st_size, st.st_mtime_ns) != (it['bytes'], it['mtime_ns']):
            detail = 'source changed during check'
        elif hs != ht:
            detail = 'content differs'
        elif any(x != hs for x in earlier):
            detail = 'differs from an earlier record'
        else:
            detail = ''
        ok = detail == ''
        record(log, **base, ok=ok, sha256_source=hs, sha256_target=ht, detail=detail,
               earlier=earlier, seconds=round(time.time() - start, 1))
        print(f'    {"ok" if ok else "FAILED: " + detail}  sha256 {hs[:16]}…  '
              f'source {it["bytes"] / max(ts, 1e-9) / 1e6:.0f} MB/s, target {it["bytes"] / max(tt, 1e-9) / 1e6:.0f} MB/s',
              flush=True)
        bad += not ok
    summary(log, target)
    print(f'{len(items) - bad}/{len(items)} verified' + ('' if not bad else f', {bad} FAILED'))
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


def probe(target, log):
    _, verified, _ = state(log)
    done = failed = 0
    for key in sorted(verified):
        if not verified[key]['ok']:
            print(f'skip (not verified) {key}')
            continue
        try:
            detail = probe_one(Path(key))
            done += 1
        except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError) as e:
            detail = f'ERROR {type(e).__name__}: {e}'
            failed += 1
        record(log, event='probed', target=key, detail=detail)
        print(f'{key}\n    {detail}', flush=True)
    summary(log, target)
    print(f'{done} archives opened from the target' + (f', {failed} could not be read' if failed else ''))
    return failed == 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('plan', 'copy', 'verify', 'probe'))
    p.add_argument('--source', action='append', metavar='GROUP=FOLDER',
                   help='repeatable; default nuscene=E:\\nuscene and nuplan=E:\\nuplan')
    p.add_argument('--target', type=Path, default=DEFAULT_TARGET)
    p.add_argument('--log', type=Path, default=DEFAULT_LOG, help='local JSON-lines log (not on the target)')
    p.add_argument('--margin-gb', type=float, default=20)
    a = p.parse_args(argv)
    sources = DEFAULT_SOURCES if not a.source else tuple(
        (s.split('=', 1)[0], Path(s.split('=', 1)[1])) for s in a.source)
    try:
        if a.command == 'plan':
            plan(sources, a.target, a.log, a.margin_gb)
        elif a.command == 'copy':
            copy(sources, a.target, a.log, a.margin_gb)
        elif a.command == 'verify':
            return 0 if verify(sources, a.target, a.log) else 1
        else:
            return 0 if probe(a.target, a.log) else 1
    except Stop as e:
        print('STOPPED:', e, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
