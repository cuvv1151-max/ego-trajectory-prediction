"""V4.4c2 held-out frames: chosen from names and tokens only, then the V4.4c pipeline on a new root.

    python -m v4.prepare44c2 select       # results/v44c2_test_selection.json (committed; re-running only checks it)
    python -m v4.prepare44c2 extract      # one pass over the part-08 keyframes archive
    python -m v4.prepare44c2 project      # official calibration -> v57/<token>/scan.npz and CAM_*.npz
    python -m v4.yolo44c --root artifacts/v44c2/test
    python -m v4.prepare44c2 reference    # only after the predictions exist
    python -m v4.distance44c2 --split test

Rule: every part-08 scene not used by V4.4b (development) or V4.4c (test). Its keyframes are sorted by LiDAR
time and cut into a first and a second half; in each half the sample with the smallest sha256(sample_token)
is taken. No image, point cloud or annotation is read to choose.
"""
import argparse, hashlib, json
from pathlib import Path
from v4 import prepare44c as p44
from v4.associate44b import check
from v4.distance44c2 import DEV_SCENES, MANIFEST, SELECTION, TEST_ROOT

USED = Path('results/v44c_test_selection.json')
RULE = ('Part 08 keyframes (artifacts/v41/manifest.jsonl). Exclude the V4.4b development scenes and the 23 '
        'V4.4c test scenes. For every remaining scene, sort its samples by LiDAR time, cut them into a first half '
        '(the first floor(n/2)) and a second half, and in each half take the sample whose sha256(sample_token) is '
        'smallest. Uses names and tokens only; no images, point clouds or annotations were read.')


def log_of(row):
    return Path(row['files']['LIDAR_TOP']).name.split('__')[0]


def choose(rows, excluded):
    by_scene = {}
    for r in rows:
        if r['scene'] not in excluded:
            by_scene.setdefault(r['scene'], []).append(r)
    out = []
    for scene in sorted(by_scene, key=lambda s: (log_of(by_scene[s][0]), s)):
        ordered = sorted(by_scene[scene], key=lambda r: r['lidar_us'])
        cut = len(ordered) // 2
        for half, part in (('first', ordered[:cut]), ('second', ordered[cut:])):
            if part:
                r = min(part, key=lambda r: hashlib.sha256(r['sample_token'].encode()).hexdigest())
                out.append(dict(log=log_of(r), scene=scene, half=half, sample_token=r['sample_token'],
                                files=r['files']))
    return out


def build(manifest=MANIFEST, used=USED):
    raw = Path(manifest).read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf8').splitlines() if line.strip()]
    excluded = sorted(set(DEV_SCENES) | {s['scene'] for s in json.loads(Path(used).read_bytes())['samples']})
    check(len(excluded) == 25, 'Expected 2 development and 23 V4.4c scenes')
    samples = choose(rows, set(excluded))
    return dict(rule=RULE, manifest_sha256=hashlib.sha256(raw).hexdigest(), excluded_scenes=excluded,
                scenes=len({s['scene'] for s in samples}), frames=len(samples), samples=samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('select', 'extract', 'project', 'reference'))
    p.add_argument('--keyframes', type=Path, default=p44.KEYFRAMES)
    p.add_argument('--meta', type=Path, default=p44.META)
    a = p.parse_args()
    if a.step == 'select':
        sel = build()
        new = p44.write_new(SELECTION, json.dumps(sel, indent=2) + '\n')
        print(('written' if new else 'unchanged'), SELECTION, sel['scenes'], 'scenes', sel['frames'], 'frames')
        return
    samples = p44.selection(SELECTION)
    if a.step == 'extract':
        p44.extract(samples, a.keyframes, root=TEST_ROOT)
    elif a.step == 'project':
        p44.project(samples, root=TEST_ROOT)
    else:
        p44.reference(samples, root=TEST_ROOT, archive=a.meta)


if __name__ == '__main__':
    main()
