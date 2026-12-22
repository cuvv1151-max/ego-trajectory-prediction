"""V4.5 perception frames: every keyframe of the V4.5 development or test scenes, three front cameras.

    python -m v4.frames45 extract --split dev     # one pass over the part-08 keyframes archive
    python -m v4.frames45 project --split dev     # V5.7 projection of each scan into the three front cameras
    python -m v4.yolo44c --root artifacts/v45/dev # the pinned V4.4a segmenter, V4.4a settings

Splits (v4/v45.md): dev = the 25 part-08 scenes already used by V4.4b/V4.4c, test = the 60 V4.4c2 test scenes.
Layout under artifacts/v45/<split>: v57/pilot/tasks.json and images/, v57/<token>/scan.npz (points in the LiDAR
frame, float32, plus the LiDAR-to-world matrix) and CAM_FRONT*.npz (ids, uv, z, size), as in V4.4. The LiDAR
file is converted while it streams out of the archive, so no raw copy is kept. Existing files are checked and
never overwritten. Only images and point clouds are read; no annotation.
"""
import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from v4.associate44b import check
from v4.prepare44c import KEYFRAMES, sha, write_new

CAMS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
BASE = Path('artifacts/v41')


def scenes(split, manifest=BASE / 'manifest.jsonl', selection=Path('results/v44c2_test_selection.json')):
    """dev: the 25 scenes V4.4c2 excluded (V4.4b and V4.4c); test: the 60 scenes it tested on."""
    sel = json.loads(Path(selection).read_bytes())
    used = set(sel['excluded_scenes'])
    tested = {s['scene'] for s in sel['samples']}
    check(len(used) == 25 and len(tested) == 60 and not used & tested, 'Unexpected V4.4c2 selection')
    want = used if split == 'dev' else tested
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding='utf8').splitlines() if line.strip()]
    out = sorted((r for r in rows if r['scene'] in want), key=lambda r: (r['scene'], r['lidar_us']))
    check({r['scene'] for r in out} == want, 'Scenes missing from the manifest')
    return out


class Calibration:
    def __init__(self, base=BASE):
        from v4.audit import transform
        self.T = transform
        self.subset, self.poses = json.loads((base / 'subset.json').read_bytes())
        self.cal = {r['token']: r for r in json.loads((base / 'meta/calibrated_sensor.json').read_bytes())}

    def rows(self, token):
        return {r['filename'].split('/')[1]: r for r in self.subset[token]}

    def world(self, row):
        return self.T(self.poses[row['ego_pose_token']]) @ self.T(self.cal[row['calibrated_sensor_token']])


def root_of(split):
    return Path('artifacts/v45') / split


def save_scan(path, raw, world):
    points = np.frombuffer(raw, '<f4').reshape(-1, 5)[:, :3].copy()
    arrays = dict(points=points, world=world)
    if path.exists():
        with np.load(path) as f:
            check(set(f.files) == set(arrays) and all(np.array_equal(f[k], v) for k, v in arrays.items()),
                  f'{path} exists with different content; not overwritten')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    tmp = path.with_name(path.name + '.part')
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)
    return True


def extract(samples, root, archive=KEYFRAMES, cal=None):
    cal = cal or Calibration()
    kit = root / 'v57/pilot'
    need = {}
    for s in samples:
        for c in CAMS:
            dest = kit / 'images' / Path(s['files'][c]).name
            if not dest.exists():
                need[s['files'][c]] = ('image', dest, None)
        dest = root / 'v57' / s['sample_token'] / 'scan.npz'
        if not dest.exists():
            need[s['files']['LIDAR_TOP']] = ('scan', dest, s['sample_token'])
    print(f'{len(samples)} frames, {len(need)} files to extract', flush=True)
    if need:
        check(Path(archive).is_file(), f'Archive not found: {archive}')
        with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
            for m in tar:
                if m.name in need and m.isfile():
                    kind, dest, token = need.pop(m.name)
                    with tar.extractfile(m) as src:
                        raw = src.read()
                    if kind == 'scan':
                        laser = cal.rows(token)['LIDAR_TOP']
                        check(laser['filename'] == m.name, 'Selection and metadata disagree')
                        save_scan(dest, raw, cal.world(laser))
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest.with_name(dest.name + '.part')
                        tmp.write_bytes(raw)
                        tmp.replace(dest)
                    if not need:
                        break
        check(not need, f'{len(need)} files missing from the archive, e.g. {next(iter(need), "")}')
    tasks = [dict(token=s['sample_token'], camera=c, image='images/' + Path(s['files'][c]).name,
                  sha256=sha(kit / 'images' / Path(s['files'][c]).name)) for s in samples for c in CAMS]
    write_new(kit / 'tasks.json', json.dumps(tasks, indent=1))
    print(len(tasks), 'views ready', flush=True)
    return tasks


def project(samples, root, cal=None):
    from PIL import Image
    from v5.project57 import indexed
    cal = cal or Calibration()
    for k, s in enumerate(samples):
        token = s['sample_token']
        rows = cal.rows(token)
        with np.load(root / 'v57' / token / 'scan.npz') as f:
            points, world = f['points'], f['world']
        check(np.allclose(world, cal.world(rows['LIDAR_TOP'])), 'Scan pose differs from the metadata')
        for c in CAMS:
            r = rows[c]
            size = (r['width'], r['height'])
            image = root / 'v57/pilot/images' / Path(r['filename']).name
            with Image.open(image) as im:
                check(im.size == size, f'Image size differs: {image}')
            ids, uv, z, keep = indexed(points, world, cal.world(r),
                                       np.array(cal.cal[r['calibrated_sensor_token']]['camera_intrinsic']), size)
            arrays = dict(ids=ids[keep], uv=uv[keep], z=z[keep], size=np.array(size))
            path = root / 'v57' / token / (c + '.npz')
            if path.exists():
                with np.load(path) as f:
                    check(all(np.array_equal(f[n], v) for n, v in arrays.items()),
                          f'{path} exists with different content; not overwritten')
            else:
                np.savez(path, **arrays)
        if (k + 1) % 100 == 0:
            print(k + 1, 'frames projected', flush=True)
    print(len(samples), 'frames projected', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('extract', 'project'))
    p.add_argument('--split', choices=('dev', 'test'), required=True)
    p.add_argument('--keyframes', type=Path, default=KEYFRAMES)
    a = p.parse_args()
    samples = scenes(a.split)
    root = root_of(a.split)
    if a.step == 'extract':
        extract(samples, root, a.keyframes)
    else:
        project(samples, root)


if __name__ == '__main__':
    main()
