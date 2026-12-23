"""V6 on the GPU server: nuImages as a segmentation set, three fine-tuned models, one archive to take home (v6/plan.md).

    python -m v6.server check [WORK]    # GPU, disk, packages, and the COCO weights by their SHA-256
    python -m v6.server all [WORK]      # the check and every step below; finished steps are skipped

    prepare   waits for the download, then WORK/set: images at 640 pixels, polygon labels, lists, prepare.json
    time      one epoch measured on a tenth of the set; timing.json fixes 30 or 20 epochs by the rule of the plan
    train     seeds 17, 37 and 73; a stopped one goes on from its last epoch
    report    AP by day and by night for the COCO weights and every seed, then WORK/v6_results.zip

WORK holds the two nuImages archives (default /root/autodl-tmp/nuimages). Needs ultralytics and pycocotools.
"""
import base64
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('YOLO_OFFLINE', 'true')  # no version checks, no fonts, no other weights

WORK = Path('/root/autodl-tmp/nuimages')
ARCHIVES = {'nuimages-v1.0-all-metadata.tgz': 639386088, 'nuimages-v1.0-all-samples.tgz': 16381401772}
WEIGHTS = 'yolo26n-seg.pt'
WEIGHTS_SHA = '361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f'  # as used since V4.4a
SOURCES = ('https://github.com/ultralytics/assets/releases/download/v8.4.0/' + WEIGHTS,
           'https://hf-mirror.com/Ultralytics/YOLO26/resolve/main/' + WEIGHTS)
SEEDS, SIZE, BATCH = (17, 37, 73), 640, 64
EPOCHS, SHORT, LIMIT = 30, 20, 8.    # epochs; fewer if one epoch takes more than LIMIT minutes
NIGHT_SHARE = 1/3

# The ten nuScenes detection classes, with COCO's names where it has them: their weights then carry over.
NAMES = ('car', 'truck', 'bus', 'trailer', 'construction_vehicle', 'person', 'motorcycle', 'bicycle', 'traffic_cone',
         'barrier')
CLASS = {'vehicle.car': 0, 'vehicle.truck': 1, 'vehicle.bus.bendy': 2, 'vehicle.bus.rigid': 2, 'vehicle.trailer': 3,
         'vehicle.construction': 4, 'human.pedestrian.adult': 5, 'human.pedestrian.child': 5,
         'human.pedestrian.construction_worker': 5, 'human.pedestrian.police_officer': 5, 'vehicle.motorcycle': 6,
         'vehicle.bicycle': 7, 'movable_object.trafficcone': 8, 'movable_object.barrier': 9}
VEHICLES = {0: 2, 1: 7, 2: 5}        # car, truck and bus here and in COCO: what the pipeline uses

# Days on which development or test scenes were recorded, per city (v6/plan.md 3).
SKIP = dict(boston={'2018-08-28', '2018-08-30', '2018-09-18'},
            singapore={'2018-09-25', '2018-09-26', '2018-10-02', '2018-10-08', '2018-11-14', '2018-11-21'})
PLACES = dict(boston=(42.35, -71.05), singapore=(1.30, 103.80))


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def save(path, data):
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    part.replace(path)


def cores():
    """CPUs that this container may use. The host shows more."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    for quota, period in (('cpu.max', None), ('cpu/cpu.cfs_quota_us', 'cpu/cpu.cfs_period_us')):
        try:
            text = Path('/sys/fs/cgroup', quota).read_text().split()
            a, b = text if period is None else (text[0], Path('/sys/fs/cgroup', period).read_text())
            if a != 'max' and int(a) > 0:
                count = min(count, max(1, int(a)//int(b)))
        except (OSError, ValueError):
            pass
    return count


def wait(path, size, patience=600):
    """Return when path has its full size. Give up when it has not grown for patience seconds."""
    seen, since = -1, time.time()
    while (have := path.stat().st_size if path.exists() else 0) != size:
        if have != seen:
            seen, since = have, time.time()
            print(f'Waiting for {path.name}: {100*have/size:.0f}%', flush=True)
        elif time.time() - since > patience:
            raise SystemExit(f'{path.name} stopped at {have} of {size} bytes. Go on with the download, then run again.')
        time.sleep(60)


# ---------- prepare ----------

def sun(us, lat, lon):
    """Elevation of the sun in degrees at a Unix time in microseconds (low-precision almanac formula)."""
    n = us/86400e6 - 10957.5  # days since 2000-01-01 12:00 UTC
    g = math.radians(357.528 + .9856003*n)
    along = math.radians(280.460 + .9856474*n) + math.radians(1.915)*math.sin(g) + math.radians(.020)*math.sin(2*g)
    tilt = math.radians(23.439 - 4e-7*n)
    dec = math.asin(math.sin(tilt)*math.sin(along))
    hour = math.radians(280.46061837 + 360.98564736629*n + lon) - math.atan2(math.cos(tilt)*math.sin(along),
                                                                             math.cos(along))
    lat = math.radians(lat)
    return math.degrees(math.asin(math.sin(lat)*math.sin(dec) + math.cos(lat)*math.cos(dec)*math.cos(hour)))


def city(location, name):
    """The city of a log and its latitude and longitude. For any other city, the longitude comes from the time zone in
    the file name, as in n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800367912460.jpg, and the latitude is 40."""
    for place, at in PLACES.items():
        if place in location.lower():
            return place, at
    zone = re.search(r'([+-]\d\d)\d\d__', name)
    return 'other', (40., 15*int(zone[1]) if zone else 0.)


def tables(archive, wanted=('category', 'log', 'sample', 'sample_data', 'object_ann'), splits=('train', 'val')):
    """{split: {table: rows}}, read in one pass. Of sample_data only the annotated images are kept."""
    out = {s: {} for s in splits}
    with tarfile.open(archive, 'r|*', bufsize=1 << 20) as tar:
        for member in tar:
            folder, _, name = member.name.rpartition('/')
            split, table = folder.rpartition('v1.0-')[2], Path(name).stem
            if split in out and table in wanted:
                rows = json.load(tar.extractfile(member))
                out[split][table] = [r for r in rows if r['is_key_frame']] if table == 'sample_data' else rows
                print(f'  {split} {table}: {len(out[split][table])} rows', flush=True)
    missing = [(s, t) for s in splits for t in wanted if t not in out[s]]
    if missing:
        raise SystemExit(f'Tables missing from {Path(archive).name}: {missing}')
    return out


def select(split, t):
    """The images of one split outside the skipped days: {member name: image}, and the counts for prepare.json."""
    logs, samples = ({r['token']: r for r in t[k]} for k in ('log', 'sample'))
    category = {r['token']: r['name'] for r in t['category']}
    images, by_token, skipped, days = {}, {}, 0, set()
    for r in t['sample_data']:
        log, name = logs[samples[r['sample_token']]['log_token']], Path(r['filename']).name
        place, at = city(log['location'], name)
        if {log['date_captured'], name[5:15]} & SKIP.get(place, set()):
            skipped += 1
            days.add(f"{place} {log['date_captured']}")
            continue
        images[r['filename']] = by_token[r['token']] = dict(
            split=split, name=name, night=sun(r['timestamp'], *at) < 0, place=place, objects=[])
    boxes_only = ignored = 0
    for r in t['object_ann']:
        image = by_token.get(r['sample_data_token'])
        if image is None:
            continue
        c = CLASS.get(category[r['category_token']])
        if c is None:
            ignored += 1
            continue
        boxes_only += r['mask'] is None
        image['objects'].append((c, r['mask'] and r['mask']['counts'], r['bbox']))
    nights = [i['night'] for i in images.values()]
    return images, dict(images=len(images), night=sum(nights), skipped_images=skipped, skipped_days=sorted(days),
                        logs=len(logs), places=dict(Counter(i['place'] for i in images.values())),
                        objects_of_other_kinds=ignored, objects_without_mask=boxes_only)


def outline(mask):
    """One closed polygon (n, 2) in pixels around a binary mask, its parts joined at their nearest points, or None."""
    import cv2
    import numpy as np
    from ultralytics.data.converter import merge_multi_segment
    parts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    parts = [p.reshape(-1, 2) for p in (cv2.approxPolyDP(p, 1, True) for p in parts) if len(p) >= 3]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else np.concatenate(merge_multi_segment([p.ravel() for p in parts]))


def convert(job):
    """Write one image at SIZE pixels and its labels. Returns the number of labelled and of dropped objects."""
    import cv2
    import numpy as np
    from pycocotools import mask as coco
    out, image, data = job
    cv2.setNumThreads(0)  # one core per process
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        print('  unreadable:', image['name'], flush=True)  # training leaves out files that are not there
        return 0, 0
    h, w = pixels.shape[:2]
    small = cv2.resize(pixels, (SIZE, round(h*SIZE/w)), interpolation=cv2.INTER_LINEAR)  # as the detector's loader does
    lines, dropped = [], 0
    for c, counts, (x0, y0, x1, y1) in image['objects']:
        if counts is None:
            polygon = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        else:
            polygon = outline(coco.decode(dict(size=[h, w], counts=base64.b64decode(counts))))
        if polygon is None:
            dropped += 1
            continue
        lines.append(' '.join([str(c), *(f'{v:.5f}' for v in (polygon/[w, h]).clip(0, 1).ravel())]))
    stem = Path(image['name']).stem
    (out/'labels'/image['split']/f'{stem}.txt').write_text('\n'.join(lines))
    cv2.imwrite(str(out/'images'/image['split']/image['name']), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return len(lines), dropped


def bounded(pool, work, jobs, limit):
    """pool.imap_unordered that keeps at most limit jobs in memory."""
    gate = threading.Semaphore(limit)

    def feed():
        for job in jobs:
            gate.acquire()
            yield job
    for result in pool.imap_unordered(work, feed()):
        gate.release()
        yield result


def repeats(day, night, share=NIGHT_SHARE, seed=0):
    """The training list: every day image once, night images repeated until they are the given share."""
    want = max(len(night), round(share/(1 - share)*len(day))) if night else 0
    whole, rest = divmod(want, len(night)) if night else (0, 0)
    return sorted(day + night*whole + random.Random(seed).sample(night, rest))


def prepare(work):
    out = work/'set'
    if (out/'prepare.json').exists():
        return
    for name, size in ARCHIVES.items():
        wait(work/name, size)
    start = time.time()
    print('Reading the tables', flush=True)
    counts, images = {}, {}
    for split, t in tables(work/'nuimages-v1.0-all-metadata.tgz').items():
        found, counts[split] = select(split, t)
        images.update(found)
        t.clear()
        for kind in ('images', 'labels'):
            (out/kind/split).mkdir(parents=True, exist_ok=True)
    todo, workers = dict(images), cores()
    print(f'Converting {len(todo)} images with {workers} processes', flush=True)

    def jobs():
        with tarfile.open(work/'nuimages-v1.0-all-samples.tgz', 'r|*', bufsize=1 << 20) as tar:
            for member in tar:
                image = todo.pop(member.name.lstrip('./'), None)
                if image is not None:
                    yield out, image, tar.extractfile(member).read()
    kept = dropped = 0
    with Pool(workers) as pool:
        for n, (a, b) in enumerate(bounded(pool, convert, jobs(), 8*workers), 1):
            kept, dropped = kept + a, dropped + b
            if n % 10000 == 0:
                print(f'  {n} images, {(time.time() - start)/60:.1f} min', flush=True)
    if todo:
        raise SystemExit(f'{len(todo)} images are missing from the archive, for example {next(iter(todo))}')
    path = lambda i: str(out/'images'/i['split']/i['name'])
    part = lambda split, night: [path(i) for i in images.values() if i['split'] == split and i['night'] == night]
    night = set(part('train', True))
    train = repeats(part('train', False), sorted(night))
    lists = dict(train=train, val=part('val', False) + part('val', True), val_day=part('val', False),
                 val_night=part('val', True), time_train=train[::10])
    lists['time_val'] = sorted(lists['val'])[::10]
    for name, rows in lists.items():
        (out/f'{name}.txt').write_text('\n'.join(rows) + '\n')
    names = '\n'.join(f'  {i}: {n}' for i, n in enumerate(NAMES))
    for name, a, b in (('full', 'train', 'val'), ('time', 'time_train', 'time_val'), ('day', 'train', 'val_day'),
                       ('night', 'train', 'val_night')):
        (out/f'{name}.yaml').write_text(f'path: {out}\ntrain: {a}.txt\nval: {b}.txt\nnames:\n{names}\n')
    save(out/'prepare.json', dict(splits=counts, objects=kept, objects_too_small=dropped,
                                  night_in_train_list=sum(p in night for p in train),
                                  lists={k: len(v) for k, v in lists.items()},
                                  minutes=round((time.time() - start)/60, 1)))
    print((out/'prepare.json').read_text(), flush=True)


# ---------- training ----------

def fit(work, seed, epochs, data, name, **more):
    from ultralytics import YOLO
    import torch
    model = YOLO(str(work/WEIGHTS))
    for event, action in more.pop('callbacks', {}).items():
        model.add_callback(event, action)
    model.train(data=str(work/f'set/{data}.yaml'), epochs=epochs, imgsz=SIZE, batch=BATCH, seed=seed, workers=cores(),
                device=0 if torch.cuda.is_available() else 'cpu', project=str(work/'runs'), name=name, exist_ok=True,
                plots=False, **more)
    return model


def measure(work):
    """Minutes per epoch, training and validation, from the second epoch on a tenth of both lists."""
    if (work/'timing.json').exists():
        return
    marks = []
    fit(work, 0, 3, 'time', 'time', close_mosaic=0,  # mosaics from the start, as in most epochs of the real runs
        callbacks=dict(on_fit_epoch_end=lambda trainer: marks.append(time.time())))
    minutes = 10*(marks[1] - marks[0])/60
    epochs = EPOCHS if minutes <= LIMIT else SHORT
    save(work/'timing.json', dict(minutes_per_epoch=round(minutes, 2), limit=LIMIT, epochs=epochs,
                                  hours_for_three_seeds=round(3*epochs*minutes/60, 1)))
    print((work/'timing.json').read_text(), flush=True)


def finished(run, epochs):
    table = run/'results.csv'
    return table.exists() and len(table.read_text().strip().splitlines()) > epochs and (run/'weights/best.pt').exists()


def train(work, seed):
    run, epochs = work/f'runs/seed{seed}', json.loads((work/'timing.json').read_text())['epochs']
    if (run/'done.json').exists():
        return
    if not finished(run, epochs):
        if (run/'weights/last.pt').exists():
            from ultralytics import YOLO
            print(f'Seed {seed} goes on from its last epoch', flush=True)
            YOLO(str(run/'weights/last.pt')).train(resume=True)
        else:
            shutil.rmtree(run, ignore_errors=True)
            fit(work, seed, epochs, 'full', run.name)
    if not finished(run, epochs):
        raise SystemExit(f'Seed {seed} did not reach {epochs} epochs')
    save(run/'done.json', dict(seed=seed, epochs=epochs, sha256=sha(run/'weights/best.pt')))


# ---------- report ----------

def coco_labels(work):
    """The validation set with COCO's class numbers for car, truck and bus only, to score the COCO weights."""
    from ultralytics import YOLO
    out, base = work/'set', work/'set/coco'
    (base/'labels/val').mkdir(parents=True, exist_ok=True)
    (base/'images').mkdir(exist_ok=True)
    if not (base/'images/val').exists():
        (base/'images/val').symlink_to(out/'images/val', target_is_directory=True)
    for file in (out/'labels/val').glob('*.txt'):
        rows = [line.split(' ', 1) for line in file.read_text().splitlines()]
        (base/'labels/val'/file.name).write_text('\n'.join(f'{VEHICLES[int(c)]} {p}' for c, p in rows
                                                          if int(c) in VEHICLES))
    names = '\n'.join(f'  {i}: {n}' for i, n in YOLO(str(work/WEIGHTS)).names.items())
    for part in ('day', 'night'):
        rows = (out/f'val_{part}.txt').read_text().splitlines()
        (base/f'val_{part}.txt').write_text('\n'.join(str(base/'images/val'/Path(r).name) for r in rows) + '\n')
        (base/f'{part}.yaml').write_text(f'path: {base}\ntrain: val_{part}.txt\nval: val_{part}.txt\nnames:\n{names}\n')


def score(weights, data, vehicles, work):
    """Box and mask AP (50-95) and AP50: the mean over all classes, and over car, truck and bus."""
    from ultralytics import YOLO
    import torch
    result = YOLO(str(weights)).val(data=str(data), imgsz=SIZE, batch=BATCH, workers=cores(), plots=False,
                                    verbose=False, device=0 if torch.cuda.is_available() else 'cpu',
                                    project=str(work/'runs'), name='val', exist_ok=True)
    out = {}
    for kind, metric in (('box', result.box), ('mask', result.seg)):
        ap = dict(zip(metric.ap_class_index.tolist(), zip(metric.ap.tolist(), metric.ap50.tolist())))
        mean = lambda classes: [round(100*sum(ap[c][k] for c in classes)/max(len(classes), 1), 2) for k in (0, 1)]
        out[kind] = dict(all=mean(list(ap)), vehicles=mean([c for c in vehicles if c in ap]),
                         classes={result.names[c]: [round(100*v, 2) for v in values] for c, values in ap.items()})
    return out


def report(work):
    import torch
    import ultralytics
    target = work/'v6_results.zip'
    if target.exists():
        return
    coco_labels(work)
    runs = {f'seed{s}': work/f'runs/seed{s}' for s in SEEDS}
    record = dict(coco={p: score(work/WEIGHTS, work/f'set/coco/{p}.yaml', VEHICLES.values(), work)
                        for p in ('day', 'night')})
    for name, run in runs.items():
        record[name] = {p: score(run/'weights/best.pt', work/f'set/{p}.yaml', VEHICLES, work)
                        for p in ('full', 'day', 'night')}
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=Path(__file__).parent)
    record['machine'] = dict(commit=commit.stdout.strip(), python=platform.python_version(), torch=torch.__version__,
                             ultralytics=ultralytics.__version__, cores=cores(),
                             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    save(work/'report.json', record)
    files = {'timing.json': work/'timing.json', 'report.json': work/'report.json',
             'prepare.json': work/'set/prepare.json'}
    for name, run in runs.items():
        files.update({f'{name}/{f}': run/f for f in ('args.yaml', 'results.csv', 'done.json', 'weights/best.pt')})
    with zipfile.ZipFile(work/'v6_results.zip.part', 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json', json.dumps({k: sha(v) for k, v in files.items()}, indent=2))
        for name, file in files.items():
            z.write(file, name)
    (work/'v6_results.zip.part').replace(target)


# ---------- the whole run ----------

def check(work):
    target = work/WEIGHTS
    for source in SOURCES:
        if target.exists() and sha(target) == WEIGHTS_SHA:
            break
        print('Fetching', source, flush=True)
        try:
            with urllib.request.urlopen(source, timeout=60) as r:
                target.write_bytes(r.read())
        except OSError as problem:
            print('  failed:', problem, flush=True)
    if not target.exists() or sha(target) != WEIGHTS_SHA:
        target.unlink(missing_ok=True)
        raise SystemExit(f'Upload {WEIGHTS} (artifacts/v44a on the PC) to {work}, then run this again.')
    import torch
    import ultralytics
    __import__('pycocotools')
    free, gpu = shutil.disk_usage(work).free/1e9, torch.cuda.is_available()
    print(f'{torch.cuda.get_device_name(0) if gpu else "NO GPU"}, {cores()} CPUs, {free:.0f} GB free, '
          f'torch {torch.__version__}, ultralytics {ultralytics.__version__}', flush=True)
    if free < 15 and not (work/'set/prepare.json').exists():
        raise SystemExit('Less than 15 GB free')
    if not gpu:
        raise SystemExit('No GPU: start the server with its GPU')
    import numpy as np
    model = ultralytics.YOLO(str(target))       # packages that do not fit together fail here and not at night
    model.predict(np.zeros((360, 640, 3), np.uint8), device=0, verbose=False)
    for name, size in ARCHIVES.items():
        have = (work/name).stat().st_size if (work/name).exists() else 0
        print(f'{name}: {100*have/size:.0f}% downloaded', flush=True)
    print('Ready.', flush=True)


def main(command, work=WORK):
    work = Path(work).resolve()
    check(work)
    if command == 'check':
        return
    prepare(work)
    measure(work)
    for seed in SEEDS:
        train(work, seed)
    report(work)
    target = work/'v6_results.zip'
    print(f'ALL DONE: {target}, {target.stat().st_size/1e6:.1f} MB, sha256 {sha(target)}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ('check', 'all'):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
