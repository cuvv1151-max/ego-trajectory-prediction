"""Vehicles from three cameras and the LiDAR for every arm of v6/plan.md: one file per arm and scene in artifacts/v6.

    python -m v6.detect weights v6_results.zip     # the models from the server, checked against its fingerprints
    python -m v6.detect dev [ARM ...]              # development scenes; all arms, or for example A C
    python -m v6.detect test                       # part 05 and part 10; needs results/v6_freeze.json
    python -m v6.detect time                       # milliseconds per image, one arm at a time

Everything the detector reports from score LOW up is kept with its position, so the thresholds are applied
afterwards (v6/score.py). The steps behind the detector are those of V4.5: LiDAR points by method H, then the
centre behind the visible surface. Finished scenes are skipped, so a stopped run goes on where it was.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT = Path('artifacts/v6')
COCO = Path('artifacts/v44a/yolo26n-seg.pt')
SEEDS = (17, 37, 73)
LOW = .10                       # the lowest candidate threshold
JOBS = 10                       # scenes at a time, one thread each: the results do not depend on it, the speed does
HERE, THERE = {0: 'car', 1: 'truck', 2: 'bus'}, {2: 'car', 7: 'truck', 5: 'bus'}  # class numbers of B, of COCO

# arm: weights, input size, classes
ARMS = dict(A=(COCO, 640, THERE), **{f'B{s}': (OUT/f'weights/seed{s}.pt', 640, HERE) for s in SEEDS},
            C=(COCO, 1280, THERE))
# scenes: calibration and poses, images and projected points, annotations
SETS = dict(part08a=('artifacts/v41', 'artifacts/v45/dev', 'artifacts/v45/part08_annotations.json'),
            part08b=('artifacts/v41', 'artifacts/v45/test', 'artifacts/v45/part08_annotations.json'),
            part09=('artifacts/v58/base', 'artifacts/v58/test', 'artifacts/v58/base/annotations.json'),
            part09r=('artifacts/v58/base', 'artifacts/v6/part09r', 'artifacts/v58/base/annotations.json'),
            part05=('artifacts/v59/base', 'artifacts/v59/test', 'artifacts/v59/base/annotations.json'),
            part10=('artifacts/v6/base', 'artifacts/v6/part10', 'artifacts/v6/base/annotations.json'))
SPLITS = dict(dev=('part08a', 'part08b', 'part09', 'part09r'), test=('part05', 'part10'))
# scenes and keyframes, as in the plan
SIZES = dict(dev=(170, 6870), test=(166, 6704), part09r=(10, 402), part10=(81, 3259))
ARCHIVES = dict(part09r=Path('E:/nuscene/v1.0-trainval09_keyframes.tgz'),
                part10=Path('E:/nuscene/v1.0-trainval10_keyframes.tgz'))
META = Path.home()/'Downloads/v1.0-trainval_meta.tgz'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def found(arm, name, scene):
    return OUT/'found'/arm/name/f'{scene}.json'


def views(name):
    """{scene: [(sample token, camera, image file)]}."""
    base, root, _ = map(Path, SETS[name])
    lines = (base/'manifest.jsonl').read_text(encoding='utf8').splitlines()
    scene = {r['sample_token']: r['scene'] for r in map(json.loads, filter(str.strip, lines))}
    out = {}
    for t in json.loads((root/'v57/pilot/tasks.json').read_bytes()):
        out.setdefault(scene[t['token']], []).append((t['token'], t['camera'], t['image']))
    return out


# ---------- one scene ----------

_models, _frames = {}, {}


def load(arm):
    if arm not in _models:
        os.environ.update(YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str((OUT/'config').resolve()))
        import torch
        import ultralytics
        weights, size, classes = ARMS[arm]
        model = ultralytics.YOLO(str(weights))
        if model.task != 'segment' or any(model.names[k] != v for k, v in classes.items()):
            raise SystemExit(f'{weights} is not the expected model')
        _models[arm] = lambda image: model.predict(
            image, save=False, verbose=False, device='cpu', imgsz=size, conf=LOW, iou=.7, classes=list(classes),
            retina_masks=True)[0]
        _models[arm](np.zeros((900, 1600, 3), np.uint8))
        torch.set_num_threads(1)                # only now: the first image makes the library choose up to 8
    return _models[arm]


def detect(arm, image):
    return load(arm)(str(image))


def scene_vehicles(arm, name, tasks):
    """{token: detections}: box, score and category, and a world position where LiDAR points support it."""
    from v4 import distance44c as d44
    from v4 import distance44c2 as H
    from v4.lead45 import PRIOR
    base, root, _ = map(Path, SETS[name])
    if name not in _frames:
        _frames[name] = d44.Frames(base)
    out = {}
    for token, camera, image in tasks:
        rows, r = out.setdefault(token, []), detect(arm, root/'v57/pilot'/image)
        if not len(r.boxes):
            continue
        with np.load(root/'v57'/token/'scan.npz') as f:
            points, world = f['points'], f['world']
        with np.load(root/'v57'/token/f'{camera}.npz') as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        K, c2e = H.camera(_frames[name], token, camera)
        masks = r.masks.data.cpu().numpy().astype(bool)
        for j, (box, c, score) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())):
            category = ARMS[arm][2][int(c)]
            row = dict(category=category, camera=camera, instance=j, score=score, box=[round(v, 1) for v in box], n=0)
            rows.append(row)
            s = H.arm_h(uv, z, box, masks[j], 1, K, c2e)[0]
            if s.any():                         # from here on as v4/lead45.py car_objects
                p = points[ids[s]] @ world[:3, :3].T + world[:3, 3]
                surface = np.median(p[:, :2], axis=0)
                ray = surface - world[:2, 3]
                centre = surface + PRIOR[category]*ray/max(np.linalg.norm(ray), 1e-6)
                row.update(n=int(s.sum()), xy=centre.tolist())
    return out


def one(arm, name, scene, tasks):
    path = found(arm, name, scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.part')
    part.write_text(json.dumps(scene_vehicles(arm, name, tasks)), encoding='utf8')
    part.replace(path)


def run(split, arms=()):
    arms = arms or tuple(ARMS)
    for arm in arms:
        if not ARMS[arm][0].exists():
            raise SystemExit(f'{ARMS[arm][0]} is missing' + '; run the weights step first'*(arm[0] == 'B'))
    sets = {name: views(name) for name in SPLITS[split]}
    size = sum(map(len, sets.values())), sum(len(v)//3 for s in sets.values() for v in s.values())
    if size != SIZES[split]:
        raise SystemExit(f'{split}: {size[0]} scenes and {size[1]} keyframes, but the plan has {SIZES[split]}')
    todo = [(arm, name, scene, tasks) for arm in arms for name, scenes in sets.items()
            for scene, tasks in scenes.items() if not found(arm, name, scene).exists()]
    print(f'{split} {" ".join(arms)}: {len(todo)} scenes to do, {JOBS} at a time', flush=True)
    if not todo:
        return
    load(todo[0][0])                            # writes the settings file before the others look for it
    start = time.time()
    pool = ProcessPoolExecutor(JOBS, get_context('spawn'))
    try:
        for n, future in enumerate(as_completed([pool.submit(one, *t) for t in todo]), 1):
            future.result()
            if n % 20 == 0 or n == len(todo):
                spent = (time.time() - start)/60
                print(f'  {n} of {len(todo)} after {spent:.0f} min, about {spent/n*(len(todo) - n):.0f} min to go',
                      flush=True)
    finally:
        pool.shutdown(cancel_futures=True)      # after an error or Ctrl+C, do not start the remaining scenes


def measure(images=100, warm=5, threads=4):
    """Median time per image, one arm after the other, on development images with nothing else running."""
    import torch
    root = Path(SETS['part08a'][1])
    files = [root/'v57/pilot'/image for tasks in views('part08a').values() for _, _, image in tasks]
    files = files[::max(len(files)//images, 1)][:images]
    out = dict(images=len(files), threads=threads)
    for arm in ('A', 'B17', 'C'):
        load(arm)
        torch.set_num_threads(threads)
        for f in files[:warm]:
            detect(arm, f)
        spent = []
        for f in files:
            start = time.perf_counter()
            detect(arm, f)
            spent.append(1000*(time.perf_counter() - start))
        out[arm] = dict(median_ms=round(float(np.median(spent)), 1), p90_ms=round(float(np.percentile(spent, 90)), 1))
        print(arm, out[arm], flush=True)
    Path('results/v6_latency.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf8', newline='\n')


# ---------- inputs ----------

def weights(archive):
    """Unpack the server's archive, compare every file with its fingerprint, and put models and records in place."""
    with zipfile.ZipFile(archive) as z:
        data = {name: z.read(name) for name in json.loads(z.read('manifest.json'))}
        for name, digest in json.loads(z.read('manifest.json')).items():
            if hashlib.sha256(data[name]).hexdigest() != digest:
                raise SystemExit(f'{name} is damaged: copy {Path(archive).name} from the server again')
    target = {f'{name}.json': Path(f'results/v6_server_{name}.json') for name in ('prepare', 'timing', 'report')}
    for s in SEEDS:
        target[f'seed{s}/weights/best.pt'] = ARMS[f'B{s}'][0]
        target[f'seed{s}/results.csv'] = Path(f'results/v6_training_{s}.csv')
        target[f'seed{s}/args.yaml'] = OUT/f'server/seed{s}.yaml'
    for name, path in target.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data[name])
    print('In place:', ', '.join(f'seed {s} {sha(ARMS[f"B{s}"][0])[:12]}' for s in SEEDS), flush=True)


def unpack(name, scenes):
    """Images and scans of these scenes, and the scans projected into the three cameras."""
    from v4.frames45 import Calibration, extract, project
    from v5.eval58 import manifest_rows
    base, root, _ = map(Path, SETS[name])
    done = root/'done.txt'
    if done.exists():
        return
    rows, cal = manifest_rows(base, set(scenes)), Calibration(base)
    if (len({r['scene'] for r in rows}), len(rows)) != SIZES[name]:
        raise SystemExit(f'{name}: {len(rows)} keyframes, but the plan has {SIZES[name]}')
    if shutil.disk_usage(OUT).free < 8e9:
        raise SystemExit('Less than 8 GB free on this drive')
    print(f'{name}: unpacking {ARCHIVES[name]}', flush=True)
    extract(rows, root, ARCHIVES[name], cal)
    last = max(root.glob('v57/*/CAM_*.npz'), key=lambda f: f.stat().st_mtime, default=None)
    if last:
        last.unlink()                           # an earlier run was stopped, perhaps while it wrote this file
    project(rows, root, cal)
    done.write_text(f'{len(rows)} keyframes\n', encoding='utf8')


def reserved():
    """The ten part 09 scenes that V5.8 kept back, for development only."""
    chosen = json.loads((Path(SETS['part09r'][0])/'selection.json').read_bytes())
    unpack('part09r', chosen['reserved_scenes'])


def night(tmp=OUT):
    """The night test in the layout of the other parts: part 10 without the scenes of a log used in development."""
    from v4.prepare45 import extract as tables
    from v5.prepare58 import TABLES, annotations, build, members, write_new
    from v5.prepare59 import seen_logs, selection
    base = Path(SETS['part10'][0])
    if not (base/'selection.json').exists():
        print('part10: reading the archive index and the tables, some minutes', flush=True)
        available = members(ARCHIVES['part10'])
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            d = Path(d)
            tables(META, d, TABLES)
            subset, poses, manifest, scenes = build(d, available)
            ann = annotations(d, [m['sample_token'] for m in manifest])
            for n in ('calibrated_sensor', 'scene'):
                write_new(base/'meta'/f'{n}.json', (d/f'{n}.json').read_text(encoding='utf8'))
        write_new(base/'subset.json', json.dumps([subset, poses]))
        write_new(base/'manifest.jsonl', ''.join(json.dumps(m) + '\n' for m in manifest))
        write_new(base/'annotations.json', json.dumps(ann))
        write_new(base/'selection.json', json.dumps(selection(manifest, scenes, seen_logs()), indent=1))
    chosen = json.loads((base/'selection.json').read_bytes())
    if chosen['test_night_scenes'] != chosen['test_scenes']:
        raise SystemExit('part10: a test scene is not at night')
    unpack('part10', chosen['test_scenes'])


def main(command, *rest):
    OUT.mkdir(parents=True, exist_ok=True)
    if command == 'weights':
        weights(*rest)
    elif command == 'dev' and set(rest) <= set(ARMS):
        reserved()
        run('dev', rest)
    elif command == 'test':
        from v6.score import verify
        verify()
        night()
        run('test')
    elif command == 'time':
        measure()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    if len(sys.argv) < 2 or (sys.argv[1] == 'weights') != (len(sys.argv) == 3 and sys.argv[2].endswith('.zip')):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
