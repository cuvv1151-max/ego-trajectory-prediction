"""V5.9-5.11 LiDAR keyframe odometry arms (v5/v59.md 4): I (V5.8 odometry), F (I with the inlier-fraction failure
check), A (F without all detected vehicle points), M (F without the points of vehicles tracked as moving).

    python -m v5.odom59 --split dev --sweep        # F for every candidate threshold (development only)
    python -m v5.odom59 --split dev                # the four arms with the frozen threshold
    python -m v5.odom59 --split test

Per scene, consecutive keyframes only, with the V5.6 / V5.8 settings (v5/ego58.py). Points enter the vehicle frame
through the fixed LiDAR calibration; the world matrix in scan.npz (it holds the reference pose) is never read here.
The reference poses are used only to undo the world convention of the stored vehicle centres before tracking
(v5/v59.md 4). Each arm is written in the format of v5/ego58.py, so v5/eval58.py can read it.
"""
import argparse, json, math, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

SPLITS = {'dev': dict(base=Path('artifacts/v41'), scans=[Path('artifacts/v45/dev/v57'), Path('artifacts/v45/test/v57')],
                      objects=[Path('artifacts/v45/dev/objects_vehicles.json'),
                               Path('artifacts/v45/test/objects_vehicles.json')],
                      points=Path('artifacts/v59/dev/points59.npz'), out=Path('artifacts/v59/dev')),
          'test': dict(base=Path('artifacts/v59/base'), scans=[Path('artifacts/v59/test/v57')],
                       objects=[Path('artifacts/v59/test/objects_vehicles.json')],
                       points=Path('artifacts/v59/test/points59.npz'), out=Path('artifacts/v59/test'))}
ARMS = ('I', 'F', 'A', 'M')
CANDIDATES = (0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46)
S_STAR = 0.46      # inlier-fraction threshold chosen on part 08 by the v5/v59.md 5 rule (results/v59_dev_sweep.csv)
MOVING_TAU = 1.5   # V5.8 tau for arm O (v5/eval58.py TAU['O'])
MATCH = 1.0        # vehicle instance to a tracked detection, m (v4/lead45.py MERGE)
RETRY_DEG = (-12, -8, -4, 4, 8, 12)   # amendment A1 (v5/v59.md 8): heading offsets tried after a flagged pair
R_MIN, R_MAX, VOXEL_SOURCE, VOXEL_TARGET, ITERATIONS = 2.5, 50.0, 0.5, 0.35, 18   # v5/ego58.py


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def rotz(deg):
    T = np.eye(4)
    a = math.radians(deg)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T


def chain(scans, calibs, times, remove=None, threshold=None, retry=RETRY_DEG):
    """Relative poses (keyframe k+1 into keyframe k) of one scene. remove: per keyframe, scan point indices to drop
    before filtering (or None); threshold: inlier fraction below which the ICP result is not trusted. A flagged pair
    is registered again from the guess turned by each heading offset in retry; the try with the highest inlier
    fraction is kept if it reaches the threshold, otherwise the guess itself is used (amendment A1)."""
    from v4.audit import transform
    from v5.odometry import apply, voxel, target, align, predict
    from v5.odom56 import grid, seed
    poses, rel, support, failed, flagged, secs, kept, icp, recovered = [np.eye(4)], [], [], [], [], [], [], [], []
    prev = prev_grid = None
    for i, raw in enumerate(scans):
        t0 = time.perf_counter()
        keep = np.ones(len(raw), bool)
        if remove is not None and len(remove[i]):
            keep[remove[i]] = False
        r = np.linalg.norm(raw, axis=1)
        ok_range = (r > R_MIN) & (r < R_MAX)
        p = apply(transform(calibs[i]), raw[ok_range & keep])
        if i:
            guess = np.eye(4)
            if i > 1:
                ratio = (times[i] - times[i - 1]) / (times[i - 1] - times[i - 2])
                guess = np.linalg.inv(poses[-1]) @ predict(poses[-2], poses[-1], ratio)
            try:
                init = seed(prev_grid, p, guess)
                step, _, frac, _ = align(voxel(p, VOXEL_SOURCE), target(prev), init, iterations=ITERATIONS)
                bad = False
            except ValueError:
                step, frac, bad = guess, 0.0, True
            flag = (not bad) and threshold is not None and frac < threshold
            icp.append(np.round(step, 9).tolist() if flag else None)   # the rejected ICP result, for scoring
            back = False
            if flag:
                best, best_frac = None, -1.0
                for deg in retry:
                    try:
                        init = seed(prev_grid, p, guess @ rotz(deg))
                        s2, _, f2, _ = align(voxel(p, VOXEL_SOURCE), target(prev), init, iterations=ITERATIONS)
                    except ValueError:
                        continue
                    if f2 > best_frac:
                        best, best_frac = s2, f2
                back = best is not None and best_frac >= threshold
                step = best if back else guess
                frac = best_frac if back else frac
            poses.append(poses[-1] @ step)
            rel.append(np.round(step, 9).tolist())
            support.append(round(float(frac), 4))
            failed.append(bad)
            flagged.append(bool(flag))
            recovered.append(bool(back))
            secs.append(round(time.perf_counter() - t0, 4))
            kept.append(round(float((ok_range & keep).sum() / max(ok_range.sum(), 1)), 5))
        prev = voxel(p, VOXEL_TARGET)
        prev_grid = grid(p)
    return dict(relative=rel, support=support, failed=failed, flagged=flagged, recovered=recovered, seconds=secs,
                kept=kept, rejected=icp)


def moving_instances(tokens, ego, objects, odo, instances, params=None, tau=MOVING_TAU):
    """Per keyframe, the indices of vehicle instances matched (within MATCH) to a track hit at that keyframe whose
    speed is at least tau, with V5.8's frozen tracker run in the odometry frame of the given poses."""
    from v5 import track58 as tk
    out, _ = tk.run_tracker(tk.odometry_frames(tokens, ego, objects, odo), params or tk.FROZEN)
    moving = {}
    for t in tokens:
        fast = [o['raw'] for o in out[t] if o['hit'] and np.linalg.norm(o['v']) >= tau]
        idx = []
        for k, (cat, centre, ids) in enumerate(instances.get(t, [])):
            c = tk.from_vehicle(tk.to_vehicle(centre, ego[t]), odo[t])[0]
            if fast and min(np.linalg.norm(c - f) for f in fast) <= MATCH:
                idx.append(k)
        moving[t] = idx
    return moving


def scene_job(job):
    from v5 import track58 as tk
    scene, tokens, times, calibs, paths, ego, objects, instances, threshold, sweep = job
    scans = []
    for path in paths:
        with np.load(path) as f:
            scans.append(f['points'].astype(float))
    res = {}
    if sweep:
        res['I'] = chain(scans, calibs, times)
        for th in CANDIDATES:
            res[f'F{th:.2f}'] = chain(scans, calibs, times, threshold=th)
        return scene, tokens, res
    every = [np.concatenate([ids for _, _, ids in instances.get(t, [])] or [np.zeros(0, np.int32)]) for t in tokens]
    res['I'] = chain(scans, calibs, times)
    res['F'] = chain(scans, calibs, times, threshold=threshold)
    res['A'] = chain(scans, calibs, times, remove=every, threshold=threshold)
    odo = dict(zip(tokens, tk.compose(res['F']['relative'])))
    moving = moving_instances(tokens, ego, objects, odo, instances)
    some = [np.concatenate([instances[t][k][2] for k in moving[t]] or [np.zeros(0, np.int32)]) for t in tokens]
    res['M'] = chain(scans, calibs, times, remove=some, threshold=threshold)
    res['M']['moving_instances'] = [len(moving[t]) for t in tokens]
    res['A']['instances'] = [len(instances.get(t, [])) for t in tokens]
    return scene, tokens, res


def jobs(split, threshold, sweep, points=None):
    from v4.frames45 import Calibration
    from v4.lead45 import ego_track
    from v5.eval58 import manifest_rows, test_scenes
    from v5.points59 import unpack
    cfg = SPLITS[split]
    base = cfg['base']
    cal = Calibration(base)
    rows = manifest_rows(base, test_scenes(base) if split == 'test' else None)
    ego = ego_track(cal, rows)
    objs = {}
    for p in cfg['objects']:
        objs.update(json.loads(Path(p).read_bytes()))
    instances = {} if sweep else unpack(points or cfg['points'])
    order = {}
    for r in rows:
        order.setdefault(r['scene'], []).append(r)
    out = []
    for scene, rs in order.items():
        toks = [r['sample_token'] for r in rs]
        times, calibs, paths = [], [], []
        for r in rs:
            laser = cal.rows(r['sample_token'])['LIDAR_TOP']
            times.append(laser['timestamp'] / 1e6)
            calibs.append(cal.cal[laser['calibrated_sensor_token']])
            found = [d / r['sample_token'] / 'scan.npz' for d in cfg['scans'] if (d / r['sample_token'] / 'scan.npz').exists()]
            check(found, f'scan.npz missing for {r["sample_token"]}')
            paths.append(found[0])
        out.append((scene, toks, times, calibs, paths, {t: ego[t] for t in toks},
                    {t: [o['xy'] for o in objs[t]] for t in toks}, {t: instances.get(t, []) for t in toks},
                    threshold, sweep))
    return out


def run(split, workers=3, budget=None, sweep=False, out=None, threshold=None, points=None):
    cfg = SPLITS[split]
    out = Path(out or cfg['out'])
    tag = 'sweep59' if sweep else 'odom59'
    parts = out / f'{tag}_parts'
    parts.mkdir(parents=True, exist_ok=True)
    threshold = S_STAR if threshold is None else threshold
    check(sweep or threshold is not None, 'Threshold not frozen (S_STAR)')
    all_jobs = jobs(split, threshold, sweep, points)
    todo, done = [], {}
    for j in all_jobs:
        f = parts / f'{j[0]}.json'
        if f.exists():
            d = json.loads(f.read_text(encoding='utf8'))
            check(d['tokens'] == j[1] and d.get('threshold') == threshold, f'{f} was made differently; remove it')
            done[j[0]] = d
        else:
            todo.append(j)
    print(f'{len(done)} scenes done, {len(todo)} to run', flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending, queue = {}, list(todo)
        while queue or pending:
            while queue and len(pending) < workers and (budget is None or time.perf_counter() - start < budget):
                j = queue.pop(0)
                pending[pool.submit(scene_job, j)] = j[0]
            if not pending:
                break
            fut = next((f for f in pending if f.done()), next(iter(pending)))
            scene, tokens, res = fut.result()
            pending.pop(fut)
            d = dict(tokens=tokens, threshold=threshold, arms=res)
            (parts / f'{scene}.json').write_text(json.dumps(d), encoding='utf8', newline='\n')
            done[scene] = d
            print(scene, len(tokens), 'keyframes', ' '.join(f"{a}:{sum(r['flagged'])}/{sum(r['recovered'])}/{sum(r['failed'])}"
                                                            for a, r in res.items()), flush=True)
    if len(done) < len(all_jobs):
        print(f'{len(done)} of {len(all_jobs)} scenes done; run again to continue', flush=True)
        return None
    arms = list(next(iter(done.values()))['arms'])
    for arm in arms:
        scenes = {s: dict(tokens=d['tokens'], **d['arms'][arm]) for s, d in sorted(done.items())}
        th = float(arm[1:]) if sweep and arm.startswith('F') else threshold
        summary = dict(split=split, arm=arm, threshold=th, scenes=len(scenes),
                       pairs=sum(len(v['failed']) for v in scenes.values()),
                       failed=sum(sum(v['failed']) for v in scenes.values()),
                       flagged=sum(sum(v['flagged']) for v in scenes.values()),
                       recovered=sum(sum(v['recovered']) for v in scenes.values()),
                       seconds=round(sum(sum(v['seconds']) for v in scenes.values()), 1),
                       settings=dict(R_MIN=R_MIN, R_MAX=R_MAX, VOXEL_SOURCE=VOXEL_SOURCE, VOXEL_TARGET=VOXEL_TARGET,
                                     ITERATIONS=ITERATIONS, MOVING_TAU=MOVING_TAU, MATCH=MATCH, RETRY_DEG=RETRY_DEG))
        (out / f'{tag}_{arm}.json').write_text(json.dumps(dict(summary=summary, scenes=scenes)), encoding='utf8',
                                              newline='\n')
        print(json.dumps(summary), flush=True)
    return arms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--sweep', action='store_true', help='F for every candidate threshold (development only)')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--budget', type=float, help='stop starting new scenes after this many seconds')
    p.add_argument('--out', type=Path)
    p.add_argument('--points', type=Path, help='points59.npz elsewhere than the default')
    a = p.parse_args()
    check(not (a.sweep and a.split == 'test'), 'The threshold sweep is for development only')
    if a.split == 'test':
        from v5.eval59 import verify_freeze
        verify_freeze()
    run(a.split, a.workers, a.budget, a.sweep, a.out, points=a.points)


if __name__ == '__main__':
    main()
