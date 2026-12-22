"""V5.14 test scans (v5/v514.md 2): parts 02, 04 and 07 in the V5.13 layout, without any log used before.

    python -m v5.scans514 --archives E:\\nuscene          # -> artifacts/v514/test

The functions are the frozen ones of v5/scans513.py. Finished steps and existing scans are kept.
"""
import argparse, json
from pathlib import Path
from v5 import scans513 as sc

PARTS = (2, 4, 7)
OUT = Path('artifacts/v514/test')
SEEN_INDEX = Path('artifacts/v513/test/index.json')        # parts 06 and 03
MIN_SCENES = 150
PART01_LOGS = {                                             # the five part-01 scenes developed on in V5.1-5.3
    'n015-2018-07-18-11-07-57+0800', 'n015-2018-08-02-17-16-37+0800', 'n015-2018-07-18-11-18-34+0800',
    'n015-2018-07-18-11-41-49+0800', 'n015-2018-07-18-11-50-34+0800'}


def seen_logs():
    """Logs of parts 08, 09, 05 (manifests), of every part 06 / 03 scene, and of the V5.1-5.3 scenes."""
    names = set(PART01_LOGS)
    for part in (3, 6):
        f = SEEN_INDEX.with_name(f'members{part:02}.txt')
        sc.check(f.exists(), f'{f} missing: run v5.scans513 --split test first')
        names |= {sc.log_of(n) for n in f.read_text(encoding='utf8').split()}
    return names | sc.seen_logs()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archives', type=Path, default=Path('E:/nuscene'))
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    from v5.eval514 import verify_freeze
    verify_freeze()
    archives = {k: sc.archive_path(a.archives, k) for k in PARTS}
    for f in archives.values():
        sc.check(f.is_file(), f'Archive not found: {f}')
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'index.json').exists():
        part_of = {}
        for k, f in archives.items():
            cache = OUT / f'members{k:02}.txt'
            if not cache.exists():
                print('listing', f.name, flush=True)
                tmp = cache.with_suffix('.part')
                tmp.write_text('\n'.join(sorted(sc.members(f))) + '\n', encoding='utf8', newline='\n')
                tmp.replace(cache)
            part_of.update({n: k for n in cache.read_text(encoding='utf8').split()})
        print(len(part_of), 'LiDAR files; reading the tables', flush=True)
        scenes, skipped = sc.build_index(set(part_of), seen_logs(), part_of)
        sc.write_json(OUT / 'index.json', dict(scenes=scenes, skipped=skipped))
    d = json.loads((OUT / 'index.json').read_bytes())
    s = d['scenes']
    print(json.dumps(dict(scenes=len(s), per_part={k: sum(v['part'] == k for v in s.values()) for k in PARTS},
                          keyframes=sum(x['key'] for v in s.values() for x in v['stream']),
                          scans=sum(len(v['stream']) for v in s.values()), skipped=len(d['skipped']))), flush=True)
    sc.check(len(s) >= MIN_SCENES, f'Only {len(s)} test scenes (< {MIN_SCENES}): the V5.14 test is invalid')
    sc.extract(s, archives, OUT, a.workers)


if __name__ == '__main__':
    main()
