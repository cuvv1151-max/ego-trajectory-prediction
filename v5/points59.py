"""V5.9 vehicle point sets (v5/v59.md 3): for every keyframe, the scan point indices that method H selects for
each YOLO car / truck / bus instance in the three front cameras, with the instance centre computed exactly as
v4/lead45.py car_objects does.

    python -m v5.points59 --split dev     # V4.5 part-08 roots -> artifacts/v59/dev/points59.npz
    python -m v5.points59 --split test    # artifacts/v59/test -> artifacts/v59/test/points59.npz

Finished scenes are kept under <out>_parts/ and reused, so a run can be split (--budget seconds).
"""
import argparse, json, time
from pathlib import Path
import numpy as np

CATS = ('car', 'truck', 'bus')
SPLITS = {'dev': dict(base=Path('artifacts/v41'), roots=[Path('artifacts/v45/dev'), Path('artifacts/v45/test')],
                      out=Path('artifacts/v59/dev/points59.npz')),
          'test': dict(base=Path('artifacts/v59/base'), roots=[Path('artifacts/v59/test')],
                       out=Path('artifacts/v59/test/points59.npz'))}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def views(root):
    """(task index, task) of every view, with the frozen V4.4a segmenter's predictions checked."""
    from v4.associate44b import WEIGHT
    tasks = json.loads((root / 'v57/pilot/tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())
    check(seg['task'] == 'segment' and seg['sha256'] == WEIGHT and [r['task'] for r in seg['rows']] == tasks,
          'Unexpected segment predictions')
    return tasks, seg['rows']


def scene_instances(root, base, tokens, tasks, rows, frames):
    """Instances of the given keyframes: list of (token, category index, centre xy, point indices)."""
    from v4 import distance44c2 as H
    from v4.associate44b import masks_for
    from v4.lead45 import PRIOR
    out = []
    want = set(tokens)
    for i, t in enumerate(tasks):
        token, cam = t['token'], t['camera']
        if token not in want:
            continue
        boxes = rows[i]['boxes']
        if not any(b['category'] in CATS for b in boxes):
            continue
        with np.load(root / 'v57' / token / 'scan.npz') as f:
            points, world = f['points'], f['world']
        w, h = rows[i]['size']
        with np.load(root / 'v57' / token / (cam + '.npz')) as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        masks = masks_for(root / 'v44a/segment' / f'{i:03}.npz', len(boxes), h, w)
        K, c2e = H.camera(frames, token, cam)
        for j, b in enumerate(boxes):
            if b['category'] not in CATS:
                continue
            s, _ = H.arm_h(uv, z, b['xyxy'], masks[j], 1, K, c2e)
            if not s.any():
                continue
            p = points[ids[s]] @ world[:3, :3].T + world[:3, 3]
            surface = np.median(p[:, :2], axis=0)
            ray = surface - world[:2, 3]
            centre = surface + PRIOR[b['category']] * ray / max(np.linalg.norm(ray), 1e-6)
            out.append((token, CATS.index(b['category']), centre, np.unique(ids[s]).astype(np.int32)))
    return out


def pack(tokens, inst):
    """One npz-ready dict: per instance token index, category, centre and a slice of the concatenated ids."""
    index = {t: k for k, t in enumerate(tokens)}
    n = [len(x[3]) for x in inst]
    return dict(tokens=np.array(tokens), token=np.array([index[x[0]] for x in inst], np.int32),
                category=np.array([x[1] for x in inst], np.int8),
                centre=np.array([x[2] for x in inst], float).reshape(-1, 2),
                start=np.r_[0, np.cumsum(n)[:-1]].astype(np.int64) if n else np.zeros(0, np.int64),
                count=np.array(n, np.int64), ids=np.concatenate([x[3] for x in inst]) if inst else np.zeros(0, np.int32))


def unpack(path):
    """token -> list of (category index, centre xy, point indices)."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    out = {str(t): [] for t in d['tokens']}
    for k in range(len(d['token'])):
        out[str(d['tokens'][d['token'][k]])].append(
            (int(d['category'][k]), d['centre'][k], d['ids'][d['start'][k]:d['start'][k] + d['count'][k]]))
    return out


def run(split, budget=None, out=None):
    from v4 import distance44c as d44
    from v5.eval58 import manifest_rows, test_scenes
    cfg = SPLITS[split]
    out = Path(out or cfg['out'])
    parts = out.with_name(out.stem + '_parts')
    parts.mkdir(parents=True, exist_ok=True)
    base = cfg['base']
    samples = manifest_rows(base, test_scenes(base) if split == 'test' else None)
    order = {}
    for s in samples:
        order.setdefault(s['scene'], []).append(s['sample_token'])
    roots, loaded = {}, {}
    for root in cfg['roots']:
        loaded[root] = views(root)
        for t in {t['token'] for t in loaded[root][0]}:
            roots[t] = root
    check(set(roots) >= {s['sample_token'] for s in samples}, 'Views missing for some keyframes')
    frames = d44.Frames(base)
    start = time.perf_counter()
    done = 0
    for scene, toks in order.items():
        f = parts / f'{scene}.npz'
        if f.exists():
            done += 1
            continue
        if budget is not None and time.perf_counter() - start > budget:
            break
        inst = []
        for root in sorted({roots[t] for t in toks}, key=str):
            tasks, rows = loaded[root]
            inst += scene_instances(root, base, [t for t in toks if roots[t] == root], tasks, rows, frames)
        np.savez(f.with_name(f.name + '.part.npz'), **pack(toks, inst))
        f.with_name(f.name + '.part.npz').replace(f)
        done += 1
        print(scene, len(toks), 'keyframes', len(inst), 'instances', flush=True)
    if done < len(order):
        print(f'{done} of {len(order)} scenes done; run again to continue', flush=True)
        return None
    tokens, inst = [], []
    for scene, toks in order.items():
        u = unpack(parts / f'{scene}.npz')
        check(list(u) == toks, f'{scene}: parts made for other keyframes')
        tokens += toks
        inst += [(t, c, x, i) for t in toks for c, x, i in u[t]]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **pack(tokens, inst))
    summary = dict(split=split, keyframes=len(tokens), instances=len(inst), points=int(sum(len(x[3]) for x in inst)))
    print(json.dumps(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--budget', type=float, help='stop starting new scenes after this many seconds')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.split == 'test':
        from v5.eval59 import verify_freeze
        verify_freeze()
    run(a.split, a.budget, a.out)


if __name__ == '__main__':
    main()
