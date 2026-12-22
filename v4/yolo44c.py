"""Run the pinned V4.4a YOLO models on new images with exactly the V4.4a settings.

    python -m v4.yolo44c                                     # V4.4c test frames -> artifacts/v44c/test/v44a/
    python -m v4.yolo44c --detector PATH\\yolo26n.pt          # also the detector, if its SHA-256 matches V4.4a's
    python -m v4.yolo44c --root artifacts --out artifacts/v44c/devcheck --compare artifacts/v44a
                                                             # rerun on the V4.4a images and compare (reproducibility)
Existing predictions are never overwritten.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from v4.associate44b import WEIGHT, check, sha
from v4.review44b import DET_WEIGHT

CLASSES = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
CONFIG = dict(device='cpu', imgsz=640, conf=.25, iou=.7, classes=list(CLASSES), retina_masks=True)
SEGMENTER = Path('artifacts/v44a/yolo26n-seg.pt')
V44A_VERSIONS = dict(ultralytics='8.4.225', torch='2.15.0+cpu')


def load(weight, expected):
    check(Path(weight).is_file() and sha(weight) == expected, f'{weight} missing or not the pinned V4.4a weights')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_CONFIG_DIR'] = str(Path('artifacts/v44a/config').resolve())
    import ultralytics
    import torch
    torch.set_num_threads(4)
    model = ultralytics.YOLO(str(weight))
    check(model.task in ('detect', 'segment') and all(model.names[k] == v for k, v in CLASSES.items()),
          'Expected the COCO detector or segmenter')
    versions = dict(ultralytics=ultralytics.__version__, torch=torch.__version__)
    if versions != V44A_VERSIONS:
        print('WARNING: versions differ from V4.4a', versions, 'vs', V44A_VERSIONS, flush=True)
    return model, versions


def run(model, tasks, kit, out, weight_name, weight_sha, versions):
    """Same loop and checks as v4/detect44.py, for any number of views."""
    target = out / model.task
    check(not (target / 'predictions.json').exists(), f'{target / "predictions.json"} exists; not overwritten')
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, t in enumerate(tasks):
        image = kit / t['image']
        check(sha(image) == t['sha256'], f'Image hash differs: {image}')
        result = model.predict(str(image), save=False, verbose=False, **CONFIG)[0]
        h, w = result.orig_shape
        boxes = []
        for xy, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            x, y, r, b = xy
            check(0 <= x < r <= w and 0 <= y < b <= h and CONFIG['conf'] <= p <= 1, f'Bad box in view {i}')
            boxes.append(dict(category=CLASSES[int(c)], score=p, xyxy=xy))
        if model.task == 'segment' and boxes:
            masks = result.masks.data.cpu().numpy().astype(bool)
            check(masks.shape == (len(boxes), h, w), 'Mask mismatch')
            np.savez_compressed(target / f'{i:03}.npz', masks=masks)
        rows.append(dict(task=t, size=[w, h], boxes=boxes))
        if (i + 1) % 12 == 0:
            print(i + 1, 'views', sum(len(r['boxes']) for r in rows), 'boxes', flush=True)
    data = dict(weights=weight_name, sha256=weight_sha, task=model.task, config=CONFIG, **versions, rows=rows)
    (target / 'predictions.json').write_text(json.dumps(data, allow_nan=False))
    return rows


def compare(new, old):
    """Box-by-box comparison with earlier predictions of the same model on the same images."""
    a, b = json.loads((new / 'predictions.json').read_bytes()), json.loads((old / 'predictions.json').read_bytes())
    check([r['task'] for r in a['rows']] == [r['task'] for r in b['rows']], 'Different images')
    out = dict(views=len(a['rows']), same_counts=True, same_categories=True, max_box_px=0.0, max_score=0.0,
               min_mask_iou=None)
    ious = []
    for i, (x, y) in enumerate(zip(a['rows'], b['rows'])):
        if len(x['boxes']) != len(y['boxes']):
            out['same_counts'] = False
            continue
        for p, q in zip(x['boxes'], y['boxes']):
            out['same_categories'] &= p['category'] == q['category']
            out['max_box_px'] = max(out['max_box_px'], float(np.max(np.abs(np.subtract(p['xyxy'], q['xyxy'])))))
            out['max_score'] = max(out['max_score'], abs(p['score'] - q['score']))
        if a['task'] == 'segment' and x['boxes']:
            with np.load(new / f'{i:03}.npz') as f, np.load(old / f'{i:03}.npz') as g:
                for m, n in zip(f['masks'], g['masks']):
                    ious.append((m & n).sum() / max((m | n).sum(), 1))
    if ious:
        out['min_mask_iou'] = float(min(ious))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('artifacts/v44c/test'), help='holds v57/pilot/tasks.json and images')
    p.add_argument('--out', type=Path, help='default ROOT/v44a')
    p.add_argument('--detector', type=Path, help='yolo26n.pt; used only if its SHA-256 matches V4.4a')
    p.add_argument('--compare', type=Path, help='folder with earlier segment/ and detect/ predictions')
    a = p.parse_args()
    out = a.out or a.root / 'v44a'
    kit = a.root / 'v57/pilot'
    tasks = json.loads((kit / 'tasks.json').read_bytes())
    jobs = [(SEGMENTER, WEIGHT)] + ([(a.detector, DET_WEIGHT)] if a.detector else [])
    for weight, expected in jobs:
        model, versions = load(weight, expected)
        run(model, tasks, kit, out, Path(weight).name, expected, versions)
        print(model.task, 'done:', out / model.task, flush=True)
        if a.compare and (a.compare / model.task / 'predictions.json').exists():
            print(model.task, 'vs earlier:', compare(out / model.task, a.compare / model.task), flush=True)


if __name__ == '__main__':
    main()
