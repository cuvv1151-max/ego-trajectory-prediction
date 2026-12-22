"""Build the V4.4c held-out frames (results/v44c_test_selection.json) in the V4.4b layout.

    python -m v4.prepare44c extract      # one pass over the part-08 keyframes archive: 6 images + LIDAR_TOP per frame
    python -m v4.prepare44c project      # official calibration -> v57/<token>/scan.npz and CAM_*.npz (V5.7 code)
    python -m v4.yolo44c                 # pinned V4.4a models on the new images (V4.4a settings)
    python -m v4.prepare44c reference    # only after predictions exist: reference boxes from the metadata archive
    python -m v4.distance44c --split test --root artifacts/v44c/test

Everything is written under artifacts/v44c/test. A step whose outputs already exist checks them and skips;
a differing existing file stops the run instead of being overwritten. The archives are only read.
"""
import argparse, hashlib, json, shutil, tarfile, tempfile
from pathlib import Path
import numpy as np
from v4.associate44b import check, dump
from v4.audit import CAMS          # ordered list, the V5.7 camera order

ROOT = Path('artifacts/v44c/test')
BASE = Path('artifacts/v41')
SELECTION = Path('results/v44c_test_selection.json')
KEYFRAMES = Path.home() / 'Downloads/v1.0-trainval08_keyframes.tgz'
META = Path.home() / 'Downloads/v1.0-trainval_meta.tgz'
CHANNELS = tuple(CAMS) + ('LIDAR_TOP',)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection(path=SELECTION):
    sel = json.loads(Path(path).read_bytes())
    check(len(sel['samples']) > 0 and all(set(CHANNELS) <= set(s['files']) for s in sel['samples']), 'Bad selection')
    return sel['samples']


def destination(root, member):
    name = Path(member).name
    return root / ('raw' if '/LIDAR_TOP/' in member else 'v57/pilot/images') / name


def write_new(path, text):
    """Write text, or check that an existing file already holds exactly this text."""
    if path.exists():
        check(path.read_text(encoding='utf8') == text, f'{path} exists with different content; not overwritten')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf8', newline='\n')
    return True


def extract(samples, archive=KEYFRAMES, root=ROOT):
    need = {}
    for s in samples:
        for c in CHANNELS:
            dest = destination(root, s['files'][c])
            if not dest.exists():
                need[s['files'][c]] = dest
    print(f'{len(samples) * len(CHANNELS) - len(need)} files present, {len(need)} to extract', flush=True)
    if need:
        check(Path(archive).is_file(), f'Archive not found: {archive}')
        with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
            for m in tar:
                if m.name in need and m.isfile():
                    dest = need.pop(m.name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    part = dest.with_name(dest.name + '.part')
                    with tar.extractfile(m) as src, part.open('wb') as out:
                        shutil.copyfileobj(src, out, 1 << 20)
                    part.replace(dest)
                    if not need:
                        break
        check(not need, f'{len(need)} files missing from the archive, e.g. {next(iter(need), "")}')
    tasks = [dict(token=s['sample_token'], camera=c, image='images/' + Path(s['files'][c]).name,
                  sha256=sha(destination(root, s['files'][c]))) for s in samples for c in CAMS]
    write_new(root / 'v57/pilot/tasks.json', json.dumps(tasks, indent=2))
    print(len(tasks), 'views ready', flush=True)
    return tasks


def project(samples, root=ROOT, base=BASE):
    from PIL import Image
    from v4.audit import transform
    from v5.project57 import indexed
    subset, poses = json.loads((base / 'subset.json').read_bytes())
    cal = {r['token']: r for r in json.loads((base / 'meta/calibrated_sensor.json').read_bytes())}
    world = lambda r: transform(poses[r['ego_pose_token']]) @ transform(cal[r['calibrated_sensor_token']])
    for s in samples:
        token = s['sample_token']
        rows = {r['filename'].split('/')[1]: r for r in subset[token]}
        laser = rows['LIDAR_TOP']
        check(laser['filename'] == s['files']['LIDAR_TOP'], 'Selection and metadata disagree')
        points = np.fromfile(destination(root, laser['filename']), '<f4').reshape(-1, 5)[:, :3]
        folder = root / 'v57' / token
        outputs = {'scan.npz': dict(points=points, world=world(laser))}
        for c in CAMS:
            cam = rows[c]
            size = (cam['width'], cam['height'])
            image = destination(root, cam['filename'])
            with Image.open(image) as im:
                check(im.size == size, f'Image size differs: {image}')
                im.verify()
            ids, uv, z, keep = indexed(points, world(laser), world(cam),
                                       np.array(cal[cam['calibrated_sensor_token']]['camera_intrinsic']), size)
            outputs[c + '.npz'] = dict(ids=ids[keep], uv=uv[keep], z=z[keep], size=size)
        folder.mkdir(parents=True, exist_ok=True)
        for name, arrays in outputs.items():
            path = folder / name
            if path.exists():
                with np.load(path) as f:
                    check(set(f.files) == set(arrays) and all(np.array_equal(f[k], np.asarray(v)) for k, v in arrays.items()),
                          f'{path} exists with different content; not overwritten')
            else:
                np.savez(path, **arrays)
        print(token[:8], len(points), 'points', flush=True)


def reference(samples, root=ROOT, archive=META):
    """Reference boxes for evaluation only, written after the predictions exist."""
    from v4.subset import rows
    check((root / 'v44a/segment/predictions.json').is_file(),
          'Run v4.yolo44c first: references are read only after predictions are fixed')
    tokens = {s['sample_token'] for s in samples}
    files = ['instance', 'category', 'sample_annotation']
    with tempfile.TemporaryDirectory(dir=root) as d:
        with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
            for m in tar:
                if m.name in ['v1.0-trainval/' + f + '.json' for f in files]:
                    with (Path(d) / Path(m.name).name).open('wb') as f:
                        shutil.copyfileobj(tar.extractfile(m), f)
        check(all((Path(d) / (f + '.json')).exists() for f in files), 'Metadata tables missing from the archive')
        cats = {r['token']: r['name'] for r in rows(Path(d) / 'category.json')}
        cls = {r['token']: cats[r['category_token']] for r in rows(Path(d) / 'instance.json')}
        ref = {t: [] for t in sorted(tokens)}
        for a in rows(Path(d) / 'sample_annotation.json'):
            if a['sample_token'] in tokens:
                name = cls[a['instance_token']]
                if name.startswith(('vehicle.', 'human.pedestrian.')):
                    ref[a['sample_token']].append(dict(category=name, translation=a['translation'],
                                                       rotation=a['rotation'], size=a['size'], count=a['num_lidar_pts']))
    write_new(root / 'v57/reference.json', json.dumps(ref))
    print(sum(map(len, ref.values())), 'reference boxes', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('extract', 'project', 'reference'))
    p.add_argument('--keyframes', type=Path, default=KEYFRAMES)
    p.add_argument('--meta', type=Path, default=META)
    a = p.parse_args()
    samples = selection()
    if a.step == 'extract':
        extract(samples, a.keyframes)
    elif a.step == 'project':
        project(samples)
    else:
        reference(samples, archive=a.meta)


if __name__ == '__main__':
    main()
