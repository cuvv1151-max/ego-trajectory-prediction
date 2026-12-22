"""V4.5 audit data: one pass over the nuScenes metadata archive, nothing else is read.

    python -m v4.prepare45                    # archive ~/Downloads/v1.0-trainval_meta.tgz, scratch under artifacts/v45
    python -m v4.prepare45 --tmp E:\\scratch   # scratch elsewhere if the repository drive is short of space

The eight tables the forecaster and the audit need are copied to a temporary folder, used, and removed.
Outputs under artifacts/v45 (existing files are checked, never overwritten):
  windows.npz              every nuScenes forecaster window, built by the frozen src code
                           (src.datasets.nuscenes.load + src.features.motion.features), with the custom split
                           of experiments/train.py (val), the scene name and the log of each window
  scenes.json              scene token -> name, log, location, number of samples
  part08_annotations.json  for the 3432 part-08 keyframes (artifacts/v41/manifest.jsonl): scene, timestamp and
                           every vehicle / pedestrian annotation with its instance token (evaluation only)
  prepare45.json           counts and checks
"""
import argparse, hashlib, json, shutil, tarfile, tempfile
from pathlib import Path
import numpy as np
from v4.associate44b import check
from v4.subset import rows

TABLES = ('scene', 'log', 'sample', 'sample_data', 'ego_pose', 'category', 'instance', 'sample_annotation')
OUT = Path('artifacts/v45')
META = Path.home() / 'Downloads/v1.0-trainval_meta.tgz'
MANIFEST = Path('artifacts/v41/manifest.jsonl')
COUNTS = dict(windows=25556, train=20468, val=5088)       # experiments/train.py asserts the same split
NEED_FREE = 6e9


def extract(archive, dest, tables=TABLES):
    want = {f'v1.0-trainval/{t}.json': t for t in tables}
    with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
        for m in tar:
            if m.name in want and m.isfile():
                with tar.extractfile(m) as src, (dest / f'{want.pop(m.name)}.json').open('wb') as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                if not want:
                    break
    check(not want, 'Tables missing from the archive: ' + ', '.join(sorted(want.values())))


def scenes(root):
    logs = {r['token']: r for r in rows(root / 'log.json')}
    return {r['token']: dict(name=r['name'], log=logs[r['log_token']]['logfile'],
                             location=logs[r['log_token']]['location'], samples=r['nbr_samples'])
            for r in rows(root / 'scene.json')}


def part08(root, tokens):
    tokens = set(tokens)
    cats = {r['token']: r['name'] for r in rows(root / 'category.json')}
    cls = {r['token']: cats[r['category_token']] for r in rows(root / 'instance.json')}
    out = {r['token']: dict(scene=r['scene_token'], timestamp=r['timestamp'], annotations=[])
           for r in rows(root / 'sample.json') if r['token'] in tokens}
    check(set(out) == tokens, f'{len(tokens - set(out))} part-08 samples missing from sample.json')
    for a in rows(root / 'sample_annotation.json'):
        if a['sample_token'] in tokens:
            name = cls[a['instance_token']]
            if name.startswith(('vehicle.', 'human.pedestrian.')):
                out[a['sample_token']]['annotations'].append(
                    dict(instance=a['instance_token'], category=name, translation=a['translation'],
                         size=a['size'], rotation=a['rotation'], count=a['num_lidar_pts']))
    return out


def split(S):
    """The custom forecaster split of experiments/train.py: first fifth of scenes by sha256(scene token)."""
    order = sorted(set(S), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    return np.isin(S, order[: len(order) // 5])


def windows(root, counts=COUNTS):
    from src.datasets.nuscenes import load
    from src.features.motion import features
    data = features(*load(root))
    val = split(data['S'])
    if counts:
        check(len(val) == counts['windows'] and (~val).sum() == counts['train'] and val.sum() == counts['val'],
              f'Window counts differ from the frozen forecaster: {len(val)}, {(~val).sum()}, {val.sum()}')
    return dict(data, val=val)


def write_new(path, write):
    if path.exists():
        print(path, 'exists; left as it is')
        return False
    tmp = path.with_name(path.name + '.part')
    write(tmp)
    tmp.replace(path)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--meta', type=Path, default=META)
    p.add_argument('--tmp', type=Path, default=OUT)
    a = p.parse_args()
    names_out = ('windows.npz', 'scenes.json', 'part08_annotations.json', 'prepare45.json')
    if all((OUT / n).exists() for n in names_out):
        print('artifacts/v45 already complete:', (OUT / 'prepare45.json').read_text(encoding='utf8'))
        return
    check(a.meta.is_file(), f'Archive not found: {a.meta}')
    OUT.mkdir(parents=True, exist_ok=True)
    a.tmp.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(a.tmp).free
    check(free > NEED_FREE, f'{free / 1e9:.1f} GB free under {a.tmp}; need about 6 GB. Use --tmp on another drive.')
    manifest = [json.loads(line) for line in MANIFEST.read_text(encoding='utf8').splitlines() if line.strip()]
    with tempfile.TemporaryDirectory(dir=a.tmp) as d:
        d = Path(d)
        print('extracting tables ...', flush=True)
        extract(a.meta, d)
        sc = scenes(d)
        print(len(sc), 'scenes', flush=True)
        ann = part08(d, [r['sample_token'] for r in manifest])
        print(len(ann), 'part-08 keyframes,', sum(len(v['annotations']) for v in ann.values()), 'annotations', flush=True)
        data = windows(d)
        print(len(data['val']), 'windows', flush=True)
    names = np.array([sc[s]['name'] for s in data['S']])
    logs = np.array([sc[s]['log'] for s in data['S']])
    def save(t):
        with t.open('wb') as f:
            np.savez(f, names=names, logs=logs, **data)
    write_new(OUT / 'windows.npz', save)
    write_new(OUT / 'scenes.json', lambda t: t.write_text(json.dumps(sc, indent=1), encoding='utf8', newline='\n'))
    write_new(OUT / 'part08_annotations.json', lambda t: t.write_text(json.dumps(ann), encoding='utf8', newline='\n'))
    part = {r['scene'] for r in manifest}
    in08 = np.isin(names, sorted(part))
    summary = dict(archive=str(a.meta), archive_bytes=a.meta.stat().st_size, scenes=len(sc),
                   windows=int(len(names)), val_windows=int(data['val'].sum()),
                   part08_scenes=len(part), part08_windows=int(in08.sum()),
                   part08_val_windows=int((in08 & data['val']).sum()),
                   part08_val_scenes=len(set(names[in08 & data['val']])),
                   part08_annotations=sum(len(v['annotations']) for v in ann.values()))
    write_new(OUT / 'prepare45.json', lambda t: t.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8',
                                                              newline='\n'))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
