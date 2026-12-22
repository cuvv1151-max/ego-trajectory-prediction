"""V5.8 part-09 base (v5/v58.md 2): the artifacts/v41 layout for the part-09 keyframes, their annotations and the
pre-registered test selection. Run once, after the parameters are frozen.

    python -m v5.prepare58
    python -m v5.prepare58 --keyframes E:\\nuscene\\v1.0-trainval09_keyframes.tgz --meta %USERPROFILE%\\Downloads\\v1.0-trainval_meta.tgz
    python -m v5.prepare58 --tmp E:\\scratch      # table scratch elsewhere if the repository drive is short of space

Writes artifacts/v58/base/: index.txt (archive members), subset.json ([keyframe sample_data per sample, ego poses]),
meta/{calibrated_sensor,scene}.json, manifest.jsonl, annotations.json (vehicles and pedestrians per keyframe, the
fields of artifacts/v45/part08_annotations.json), selection.json and prepare58.json. Existing files are kept.
Test block: complete part-09 scenes whose log has no part-08 keyframe; the other part-09 scenes are reserved.
"""
import argparse, json, shutil, tarfile, tempfile
from pathlib import Path
from v4.audit import CAMS, LIDAR, transform
from v4.prepare45 import extract
from v4.subset import rows

TABLES = ('scene', 'log', 'sample', 'sample_data', 'ego_pose', 'calibrated_sensor', 'sensor', 'category', 'instance',
          'sample_annotation')
OUT = Path('artifacts/v58/base')
KEYFRAMES = Path('E:/nuscene/v1.0-trainval09_keyframes.tgz')
META = Path.home() / 'Downloads/v1.0-trainval_meta.tgz'
PART08 = Path('artifacts/v41/manifest.jsonl')
NEED_FREE = 6e9


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def members(archive):
    """Keyframe camera and LiDAR members of the archive (one streaming pass)."""
    names = []
    with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
        for m in tar:
            if m.isfile() and m.name.startswith(('samples/CAM_', 'samples/LIDAR_TOP/')):
                names.append(m.name)
    check(len(names) == len(set(names)), 'Duplicate archive members')
    return sorted(names)


def log_of(filename):
    return Path(filename).name.split('__')[0]


def build(meta, available):
    """subset, poses, manifest and per-scene counts for the samples whose LiDAR keyframe is in the archive."""
    lidar = {n for n in available if n.startswith('samples/LIDAR_TOP/')}
    by_sample = {}
    for r in rows(meta / 'sample_data.json'):
        if r['is_key_frame'] and r['filename'].startswith(('samples/CAM_', 'samples/LIDAR_TOP/')):
            by_sample.setdefault(r['sample_token'], []).append(r)
    subset = {k: v for k, v in by_sample.items() if any(r['filename'] in lidar for r in v)}
    tokens = {r['ego_pose_token'] for v in subset.values() for r in v}
    poses = {p['token']: p for p in rows(meta / 'ego_pose.json') if p['token'] in tokens}
    table = lambda n: {r['token']: r for r in json.loads((meta / f'{n}.json').read_bytes())}
    sensors, cal, samples, scenes = table('sensor'), table('calibrated_sensor'), table('sample'), table('scene')
    expected, manifest = set(), []
    for token, records in sorted(subset.items()):
        frames = {}
        for r in records:
            channel = sensors[cal[r['calibrated_sensor_token']]['sensor_token']]['channel']
            check(r['filename'].startswith(f'samples/{channel}/') and channel not in frames, r['filename'])
            pose = poses[r['ego_pose_token']]
            check(pose['timestamp'] == r['timestamp'] and r['sample_token'] == token, r['filename'])
            transform(pose), transform(cal[r['calibrated_sensor_token']])   # validates both
            frames[channel] = r
            expected.add(r['filename'])
        check(set(frames) == set(CAMS + [LIDAR]), f'Sample {token} lacks a camera or the LiDAR')
        lid = frames[LIDAR]
        manifest.append(dict(scene=scenes[samples[token]['scene_token']]['name'], sample_token=token,
                             lidar_us=lid['timestamp'],
                             camera_minus_lidar_us={c: frames[c]['timestamp'] - lid['timestamp'] for c in CAMS},
                             files={c: r['filename'] for c, r in frames.items()}))
    check(expected == set(available), f'Archive and metadata differ: missing {len(expected - set(available))}, '
                                      f'extra {len(set(available) - expected)}')
    manifest.sort(key=lambda a: (a['scene'], a['lidar_us']))
    return subset, poses, manifest, scenes


def annotations(meta, tokens):
    """Vehicle and pedestrian annotations per keyframe (fields of artifacts/v45/part08_annotations.json)."""
    tokens = set(tokens)
    cats = {r['token']: r['name'] for r in rows(meta / 'category.json')}
    cls = {r['token']: cats[r['category_token']] for r in rows(meta / 'instance.json')}
    out = {r['token']: dict(scene=r['scene_token'], timestamp=r['timestamp'], annotations=[])
           for r in rows(meta / 'sample.json') if r['token'] in tokens}
    check(set(out) == tokens, 'Samples missing from sample.json')
    for a in rows(meta / 'sample_annotation.json'):
        if a['sample_token'] in tokens:
            name = cls[a['instance_token']]
            if name.startswith(('vehicle.', 'human.pedestrian.')):
                out[a['sample_token']]['annotations'].append(
                    dict(instance=a['instance_token'], category=name, translation=a['translation'],
                         size=a['size'], rotation=a['rotation'], count=a['num_lidar_pts']))
    return out


def selection(manifest, scenes, part08=PART08):
    logs08 = {log_of(json.loads(l)['files']['CAM_FRONT']) for l in part08.read_text(encoding='utf8').splitlines()
              if l.strip()}
    count, logs = {}, {}
    for m in manifest:
        count[m['scene']] = count.get(m['scene'], 0) + 1
        logs.setdefault(m['scene'], set()).add(log_of(m['files']['CAM_FRONT']))
    nbr = {s['name']: s['nbr_samples'] for s in scenes.values()}
    night = {s['name'] for s in scenes.values() if 'night' in s['description'].lower()}
    check(all(len(v) == 1 for v in logs.values()), 'A scene spans two logs')
    complete = sorted(s for s in count if count[s] == nbr[s])
    test = [s for s in complete if not logs[s] & logs08]
    reserved = sorted(set(count) - set(test))
    return dict(part09_scenes=sorted(count), test_scenes=test, reserved_scenes=reserved,
                incomplete_scenes=sorted(set(count) - set(complete)), part08_logs=sorted(logs08),
                test_keyframes=sum(count[s] for s in test), test_night_scenes=sorted(set(test) & night),
                logs={s: sorted(v)[0] for s, v in sorted(logs.items())})


def write_new(path, text):
    if path.exists():
        print(path, 'exists; left as it is')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(text, encoding='utf8', newline='\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--keyframes', type=Path, default=KEYFRAMES)
    p.add_argument('--meta', type=Path, default=META)
    p.add_argument('--tmp', type=Path, default=OUT.parent)
    a = p.parse_args()
    from v5.eval58 import verify_freeze
    verify_freeze()
    if (OUT / 'prepare58.json').exists():
        print('artifacts/v58/base already complete:', (OUT / 'prepare58.json').read_text(encoding='utf8'))
        return
    check(a.keyframes.is_file(), f'Archive not found: {a.keyframes}')
    check(a.meta.is_file(), f'Archive not found: {a.meta}')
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
    sel = selection(manifest, scenes)
    write_new(OUT / 'selection.json', json.dumps(sel, indent=1))
    summary = dict(keyframes_archive=str(a.keyframes), keyframes_bytes=a.keyframes.stat().st_size,
                   meta_archive=str(a.meta), meta_bytes=a.meta.stat().st_size, members=len(available),
                   keyframes=len(manifest), part09_scenes=len(sel['part09_scenes']),
                   test_scenes=len(sel['test_scenes']), test_keyframes=sel['test_keyframes'],
                   test_night_scenes=len(sel['test_night_scenes']), reserved_scenes=len(sel['reserved_scenes']),
                   incomplete_scenes=len(sel['incomplete_scenes']),
                   annotations=sum(len(v['annotations']) for v in ann.values()))
    write_new(OUT / 'prepare58.json', json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
