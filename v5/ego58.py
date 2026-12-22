"""V5.8 arm O: LiDAR keyframe odometry with the V5.6 settings, no reference poses (v5/v58.md 4).

    python -m v5.ego58 --split test    # artifacts/v58/test/v57/<token>/scan.npz -> artifacts/v58/test/ego58.json
    python -m v5.ego58 --split dev     # part 08 scans of V4.5 (artifacts/v45/{dev,test}/v57) -> artifacts/v58/dev/

Per scene, consecutive keyframes only: BEV correlation seed and 18-iteration point-to-plane ICP (v5/odom56.py),
points 2.5-50 m from the sensor, voxels 0.5 / 0.35 m. Points are moved into the vehicle frame with the fixed
LiDAR calibration; the world matrix stored in scan.npz (it holds the reference pose) is never read. A failed pair
takes the constant-motion guess and is counted. Finished scenes are kept under <out>_parts/ and reused.
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

SPLITS = {'dev': dict(base=Path('artifacts/v41'), scans=[Path('artifacts/v45/dev/v57'), Path('artifacts/v45/test/v57')],
                      out=Path('artifacts/v58/dev/ego58.json')),
          'test': dict(base=Path('artifacts/v58/base'), scans=[Path('artifacts/v58/test/v57')],
                       out=Path('artifacts/v58/test/ego58.json'))}
R_MIN, R_MAX, VOXEL_SOURCE, VOXEL_TARGET, ITERATIONS = 2.5, 50.0, 0.5, 0.35, 18


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def scene_job(job):
    """Relative poses (4x4, keyframe k+1 into keyframe k) for one scene."""
    from v4.audit import transform
    from v5.odometry import apply, voxel, target, align, predict
    from v5.odom56 import grid, seed
    scene, tokens, times, calibs, paths = job
    start = time.perf_counter()
    poses, rel, support, failed = [np.eye(4)], [], [], []
    prev = prev_grid = None
    for i, path in enumerate(paths):
        with np.load(path) as f:
            p = f['points'].astype(float)
        r = np.linalg.norm(p, axis=1)
        p = apply(transform(calibs[i]), p[(r > R_MIN) & (r < R_MAX)])
        if i:
            guess = np.eye(4)
            if i > 1:
                ratio = (times[i] - times[i - 1]) / (times[i - 1] - times[i - 2])
                guess = np.linalg.inv(poses[-1]) @ predict(poses[-2], poses[-1], ratio)
            try:
                init = seed(prev_grid, p, guess)
                step, _, frac, _ = align(voxel(p, VOXEL_SOURCE), target(prev), init, iterations=ITERATIONS)
                ok = True
            except ValueError:
                step, frac, ok = guess, 0.0, False
            poses.append(poses[-1] @ step)
            rel.append(np.round(step, 9).tolist())
            support.append(round(float(frac), 4))
            failed.append(not ok)
        prev = voxel(p, VOXEL_TARGET)
        prev_grid = grid(p)
    return scene, dict(tokens=tokens, relative=rel, support=support, failed=failed,
                       seconds=round(time.perf_counter() - start, 2))


def jobs(split, base, scan_roots):
    from v4.frames45 import Calibration
    from v5.eval58 import manifest_rows, test_scenes
    cal = Calibration(base)
    rows = manifest_rows(base, test_scenes(base) if split == 'test' else None)
    order = {}
    for r in rows:
        order.setdefault(r['scene'], []).append(r)
    out = []
    for scene, rs in order.items():
        tokens, times, calibs, paths = [], [], [], []
        for r in rs:
            laser = cal.rows(r['sample_token'])['LIDAR_TOP']
            tokens.append(r['sample_token'])
            times.append(laser['timestamp'] / 1e6)
            calibs.append(cal.cal[laser['calibrated_sensor_token']])
            found = [d / r['sample_token'] / 'scan.npz' for d in scan_roots if (d / r['sample_token'] / 'scan.npz').exists()]
            check(found, f'scan.npz missing for {r["sample_token"]}')
            paths.append(found[0])
        out.append((scene, tokens, times, calibs, paths))
    return out


def run(split, workers=3, budget=None, out=None, scan_roots=None):
    cfg = SPLITS[split]
    out = Path(out or cfg['out'])
    parts = out.with_name(out.stem + '_parts')
    parts.mkdir(parents=True, exist_ok=True)
    todo, done = [], {}
    for j in jobs(split, cfg['base'], scan_roots or cfg['scans']):
        f = parts / f'{j[0]}.json'
        if f.exists():
            d = json.loads(f.read_text(encoding='utf8'))
            check(d['tokens'] == j[1], f'{f} was made for other keyframes; remove it')
            done[j[0]] = d
        else:
            todo.append(j)
    print(f'{len(done)} scenes done, {len(todo)} to run', flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        queue = list(todo)
        while queue or pending:
            while queue and len(pending) < workers and (budget is None or time.perf_counter() - start < budget):
                j = queue.pop(0)
                pending[pool.submit(scene_job, j)] = j[0]
            if not pending:
                break
            fut = next(iter(pending))
            for f in list(pending):
                if f.done():
                    fut = f
                    break
            scene, d = fut.result()
            pending.pop(fut)
            (parts / f'{scene}.json').write_text(json.dumps(d), encoding='utf8', newline='\n')
            done[scene] = d
            print(scene, len(d['tokens']), 'keyframes', sum(d['failed']), 'failed', d['seconds'], 's', flush=True)
    total = len(jobs(split, cfg['base'], scan_roots or cfg['scans'])) if budget else len(done)
    if len(done) == total and not queue:
        failed = sum(sum(d['failed']) for d in done.values())
        pairs = sum(len(d['failed']) for d in done.values())
        summary = dict(split=split, scenes=len(done), pairs=pairs, failed=failed,
                       seconds=round(sum(d['seconds'] for d in done.values()), 1),
                       settings=dict(R_MIN=R_MIN, R_MAX=R_MAX, VOXEL_SOURCE=VOXEL_SOURCE, VOXEL_TARGET=VOXEL_TARGET,
                                     ITERATIONS=ITERATIONS))
        out.write_text(json.dumps(dict(summary=summary, scenes=dict(sorted(done.items())))), encoding='utf8',
                       newline='\n')
        print(json.dumps(summary), flush=True)
        return summary
    print(f'{len(done)} scenes done so far; run again to continue', flush=True)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--budget', type=float, help='stop starting new scenes after this many seconds')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.split == 'test':
        from v5.eval58 import verify_freeze
        verify_freeze()
    run(a.split, a.workers, a.budget, a.out)


if __name__ == '__main__':
    main()
