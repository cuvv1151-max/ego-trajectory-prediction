"""V5.9 part-05 base (v5/v59.md 2): the layout of artifacts/v41 for the part-05 keyframes, their annotations and the
pre-registered test selection. Run once, after the parameters are frozen. The functions are those of v5/prepare58.py.

    python -m v5.prepare59
    python -m v5.prepare59 --keyframes E:\\nuscene\\v1.0-trainval05_keyframes.tgz --meta %USERPROFILE%\\Downloads\\v1.0-trainval_meta.tgz

Test block: complete part-05 scenes whose log has no keyframe in part 08 or part 09. Fewer than 40 such scenes make
the test invalid (reported, no other data substituted).
"""
import argparse, json, shutil, tempfile
from pathlib import Path
from v5.prepare58 import TABLES, META, NEED_FREE, annotations, build, check, log_of, members, write_new
from v4.prepare45 import extract

OUT = Path('artifacts/v59/base')
KEYFRAMES = Path('E:/nuscene/v1.0-trainval05_keyframes.tgz')
SEEN = (Path('artifacts/v41/manifest.jsonl'), Path('artifacts/v58/base/manifest.jsonl'))   # parts 08 and 09
MIN_SCENES = 40


def seen_logs(paths=SEEN):
    logs = set()
    for p in paths:
        check(Path(p).exists(), f'{p} missing: the part-08 and part-09 manifests define the logs already used')
        logs |= {log_of(json.loads(l)['files']['CAM_FRONT']) for l in Path(p).read_text(encoding='utf8').splitlines()
                 if l.strip()}
    return logs


def selection(manifest, scenes, seen):
    count, logs = {}, {}
    for m in manifest:
        count[m['scene']] = count.get(m['scene'], 0) + 1
        logs.setdefault(m['scene'], set()).add(log_of(m['files']['CAM_FRONT']))
    check(all(len(v) == 1 for v in logs.values()), 'A scene spans two logs')
    nbr = {s['name']: s['nbr_samples'] for s in scenes.values()}
    desc = {s['name']: s['description'].lower() for s in scenes.values()}
    complete = sorted(s for s in count if count[s] == nbr[s])
    test = [s for s in complete if not logs[s] & seen]
    return dict(part_scenes=sorted(count), test_scenes=test, reserved_scenes=sorted(set(count) - set(test)),
                incomplete_scenes=sorted(set(count) - set(complete)), seen_logs=sorted(seen),
                test_keyframes=sum(count[s] for s in test), valid=len(test) >= MIN_SCENES,
                test_night_scenes=sorted(s for s in test if 'night' in desc[s]),
                test_rain_scenes=sorted(s for s in test if 'rain' in desc[s]),
                logs={s: sorted(v)[0] for s, v in sorted(logs.items())})


def main():
    from v5.eval59 import verify_freeze
    p = argparse.ArgumentParser()
    p.add_argument('--keyframes', type=Path, default=KEYFRAMES)
    p.add_argument('--meta', type=Path, default=META)
    p.add_argument('--tmp', type=Path, default=OUT.parent)
    a = p.parse_args()
    verify_freeze()
    if (OUT / 'prepare59.json').exists():
        print('artifacts/v59/base already complete:', (OUT / 'prepare59.json').read_text(encoding='utf8'))
        return
    check(a.keyframes.is_file(), f'Archive not found: {a.keyframes}')
    check(a.meta.is_file(), f'Archive not found: {a.meta}')
    seen = seen_logs()
    OUT.mkdir(parents=True, exist_ok=True)
    a.tmp.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(a.tmp).free
    check(free > NEED_FREE, f'{free / 1e9:.1f} GB free under {a.tmp}; need about 6 GB. Use --tmp on another drive.')
    print('listing the keyframes archive ...', flush=True)
    available = members(a.keyframes)
    write_new(OUT / 'index.txt', ''.join(n + '\n' for n in available))
    print(len(available), 'camera and LiDAR keyframe files', flush=True)
    with tempfile.TemporaryDirectory(dir=a.tmp) as d:
        d = Path(d)
        print('extracting tables ...', flush=True)
        extract(a.meta, d, TABLES)
        subset, poses, manifest, scenes = build(d, available)
        print(len(manifest), 'keyframes', flush=True)
        ann = annotations(d, [m['sample_token'] for m in manifest])
        for n in ('calibrated_sensor', 'scene'):
            write_new(OUT / 'meta' / f'{n}.json', (d / f'{n}.json').read_text(encoding='utf8'))
    write_new(OUT / 'subset.json', json.dumps([subset, poses]))
    write_new(OUT / 'manifest.jsonl', ''.join(json.dumps(m) + '\n' for m in manifest))
    write_new(OUT / 'annotations.json', json.dumps(ann))
    sel = selection(manifest, scenes, seen)
    write_new(OUT / 'selection.json', json.dumps(sel, indent=1))
    summary = dict(keyframes_archive=str(a.keyframes), keyframes_bytes=a.keyframes.stat().st_size,
                   meta_archive=str(a.meta), meta_bytes=a.meta.stat().st_size, members=len(available),
                   keyframes=len(manifest), part_scenes=len(sel['part_scenes']), test_scenes=len(sel['test_scenes']),
                   test_keyframes=sel['test_keyframes'], test_rain_scenes=len(sel['test_rain_scenes']),
                   test_night_scenes=len(sel['test_night_scenes']), reserved_scenes=len(sel['reserved_scenes']),
                   incomplete_scenes=len(sel['incomplete_scenes']), valid=sel['valid'],
                   annotations=sum(len(v['annotations']) for v in ann.values()))
    write_new(OUT / 'prepare59.json', json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    check(sel['valid'], f"Only {len(sel['test_scenes'])} test scenes (< {MIN_SCENES}): the V5.9 test is invalid")


if __name__ == '__main__':
    main()
