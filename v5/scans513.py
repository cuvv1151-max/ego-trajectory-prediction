"""V5.13 LiDAR stream per scene (v5/v513.md 2): filtered keyframes and voxelised 20 Hz sweeps in the vehicle frame.

    python -m v5.scans513 --split test --archives E:\\nuscene     # parts 06 and 03 -> artifacts/v513/test
    python -m v5.scans513 --split dev  --archives E:\\nuscene     # part 05       -> artifacts/v513/dev

index.json: per scene the ordered stream (file name, time, keyframe flag, sample token), the reference ego pose of
each keyframe (scoring only) and the LiDAR calibration. scans/<scene>/<timestamp>.npy: float32 points, 2.5-50 m,
keyframes complete, sweeps reduced to 0.5 m voxels. One streaming pass per archive; existing files are kept.
"""
import argparse, json, tarfile
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np

SPLITS = {'dev': dict(parts=(5,), out=Path('artifacts/v513/dev')),
          'test': dict(parts=(6, 3), out=Path('artifacts/v513/test'))}
META = Path('artifacts/v41/meta')
SEEN = (Path('artifacts/v41/manifest.jsonl'), Path('artifacts/v58/base/manifest.jsonl'),
        Path('artifacts/v59/base/manifest.jsonl'))          # parts 08, 09, 05
R_MIN, R_MAX, VOXEL_SOURCE = 2.5, 50.0, 0.5
MIN_SCENES = 100


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def log_of(filename):
    return Path(filename).name.split('__')[0]


def seen_logs():
    out = set()
    for p in SEEN:
        out |= {log_of(json.loads(l)['files']['CAM_FRONT']) for l in p.read_text(encoding='utf8').splitlines()
                if l.strip()}
    return out


def members(archive):
    names = set()
    with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
        for m in tar:
            if m.isfile() and m.name.startswith(('samples/LIDAR_TOP/', 'sweeps/LIDAR_TOP/')):
                names.add(m.name)
    return names


def archive_path(folder, part):
    return Path(folder) / f'v1.0-trainval{part:02}_blobs_lidar.tgz'


def order_stream(records):
    """Time-ordered LiDAR records of one scene from its first keyframe to its last."""
    r = sorted(records, key=lambda x: x['timestamp'])
    keys = [i for i, x in enumerate(r) if x['is_key_frame']]
    check(keys, 'Scene without keyframes')
    r = r[keys[0]:keys[-1] + 1]
    check(all(b['timestamp'] > a['timestamp'] for a, b in zip(r, r[1:])), 'Repeated LiDAR timestamp')
    return r


def build_index(names, exclude, part_of):
    """names: archive member -> part. Scenes whose whole stream is present and whose log is not in exclude."""
    from v4.subset import rows
    scene_of = {s['token']: s for s in rows(META / 'scene.json')}
    sample = {s['token']: s['scene_token'] for s in rows(META / 'sample.json')}
    streams = {}
    for r in rows(META / 'sample_data.json'):
        if r['filename'] in names:
            streams.setdefault(sample[r['sample_token']], []).append(r)
    cal = {c['token']: c for c in rows(META / 'calibrated_sensor.json')}
    scenes, need_pose, skipped = {}, {}, {}
    for tok, rec in streams.items():
        s = scene_of[tok]
        logs = {log_of(r['filename']) for r in rec}
        nkey = sum(r['is_key_frame'] for r in rec)
        if len(logs) != 1 or nkey != s['nbr_samples'] or logs & exclude:
            skipped[s['name']] = 'log already used' if logs & exclude else 'incomplete'
            continue
        st = order_stream(rec)
        cs = {r['calibrated_sensor_token'] for r in st}
        check(len(cs) == 1, f"{s['name']}: several calibrations")
        c = cal[cs.pop()]
        scenes[s['name']] = dict(part=part_of[st[0]['filename']], log=logs.pop(), description=s['description'],
                                 calibration=dict(rotation=c['rotation'], translation=c['translation']),
                                 stream=[dict(file=r['filename'], us=r['timestamp'], key=r['is_key_frame'],
                                              token=r['sample_token']) for r in st])
        for r in st:
            if r['is_key_frame']:
                need_pose[r['ego_pose_token']] = (s['name'], r['timestamp'])
    ref = {}
    for p in rows(META / 'ego_pose.json'):
        if p['token'] in need_pose:
            name, us = need_pose[p['token']]
            check(p['timestamp'] == us, 'Pose timestamp differs')
            ref.setdefault(name, {})[us] = dict(translation=p['translation'], rotation=p['rotation'])
    for name, s in scenes.items():
        s['reference'] = [ref[name][x['us']] for x in s['stream'] if x['key']]
    return dict(sorted(scenes.items())), dict(sorted(skipped.items()))


def reduce_scan(data, calibration, key, path):
    from v4.audit import transform
    from v5.odometry import apply, voxel
    raw = np.frombuffer(data, '<f4').reshape(-1, 5)[:, :3].astype(float)
    r = np.linalg.norm(raw, axis=1)
    p = apply(transform(calibration), raw[(r > R_MIN) & (r < R_MAX)])
    if not key:
        p = voxel(p, VOXEL_SOURCE)
    path = Path(path)
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.save(f, p.astype('<f4'))
    tmp.replace(path)


def scan_path(out, scene, us):
    return out / 'scans' / scene / f'{us}.npy'


def extract(index, archives, out, workers=3, limit=None):
    need = {}
    for scene, s in index.items():
        (out / 'scans' / scene).mkdir(parents=True, exist_ok=True)
        for x in s['stream']:
            p = scan_path(out, scene, x['us'])
            if not p.exists():
                need[x['file']] = (s['calibration'], x['key'], str(p), s['part'])
    print(len(need), 'scans to extract', flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for part, archive in archives.items():
            left = {f for f, v in need.items() if v[3] == part}
            if not left:
                continue
            with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
                for m in tar:
                    if m.name not in left:
                        continue
                    cal, key, path, _ = need[m.name]
                    pending.add(pool.submit(reduce_scan, tar.extractfile(m).read(), cal, key, path))
                    left.discard(m.name)
                    done += 1
                    if done % 5000 == 0:
                        print(done, 'scans', flush=True)
                    if len(pending) > 64:
                        fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for f in fin:
                            f.result()
                    if not left or (limit and done >= limit):
                        break
            check(limit or not left, f'{len(left)} scans missing in {archive}')
            if limit and done >= limit:
                break
        for f in pending:
            f.result()
    print(done, 'scans extracted', flush=True)


def write_json(path, obj):
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(obj), encoding='utf8', newline='\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--archives', type=Path, default=Path('E:/nuscene'))
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--limit', type=int, help='stop after this many scans (run again to continue)')
    p.add_argument('--index-only', action='store_true')
    a = p.parse_args()
    if a.split == 'test':
        from v5.eval513 import verify_freeze
        verify_freeze()
    cfg = SPLITS[a.split]
    out = cfg['out']
    out.mkdir(parents=True, exist_ok=True)
    archives = {k: archive_path(a.archives, k) for k in cfg['parts']}
    for f in archives.values():
        check(f.is_file(), f'Archive not found: {f}')
    if not (out / 'index.json').exists():
        part_of = {}
        for k, f in archives.items():
            cache = out / f'members{k:02}.txt'
            if not cache.exists():
                print('listing', f.name, flush=True)
                tmp = cache.with_suffix('.part')
                tmp.write_text('\n'.join(sorted(members(f))) + '\n', encoding='utf8', newline='\n')
                tmp.replace(cache)
            part_of.update({n: k for n in cache.read_text(encoding='utf8').split()})
        print(len(part_of), 'LiDAR files; reading the tables', flush=True)
        scenes, skipped = build_index(set(part_of), seen_logs() if a.split == 'test' else set(), part_of)
        write_json(out / 'index.json', dict(scenes=scenes, skipped=skipped))
    d = json.loads((out / 'index.json').read_bytes())
    s = d['scenes']
    print(json.dumps(dict(split=a.split, scenes=len(s), per_part={k: sum(v['part'] == k for v in s.values())
                                                                  for k in archives},
                          rain=sum('rain' in v['description'].lower() for v in s.values()),
                          keyframes=sum(x['key'] for v in s.values() for x in v['stream']),
                          scans=sum(len(v['stream']) for v in s.values()), skipped=len(d['skipped']))), flush=True)
    if a.split == 'test':
        check(len(s) >= MIN_SCENES, f'Only {len(s)} test scenes (< {MIN_SCENES}): the V5.13 test is invalid')
    if not a.index_only:
        extract(s, archives, out, a.workers, a.limit)


if __name__ == '__main__':
    main()
