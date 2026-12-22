"""V5.13 odometry arms (v5/v513.md 3): F (V5.9), P (motion prior first), S (tracked through the 20 Hz sweeps).

    python -m v5.odom513 --sweep                  # P for every candidate threshold on both development parts
    python -m v5.odom513 --split dev08            # part 08, keyframes only: F and P
    python -m v5.odom513 --split dev              # part 05: F, P, S
    python -m v5.odom513 --split test             # parts 06 and 03: F, P, S

No reference pose is read here.
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from v5.odom59 import S_STAR, RETRY_DEG, R_MIN, R_MAX, VOXEL_SOURCE, VOXEL_TARGET, ITERATIONS, rotz

CANDIDATES = (0.40, 0.44, 0.48, 0.52, 0.56, 0.60)
P_STAR = 0.56      # chosen on parts 08 and 05 by the v5/v513.md 4 rule (results/v513_dev_sweep.csv)
SWEEP_ITERATIONS = 12
SPLITS = {'dev08': Path('artifacts/v513/dev08'), 'dev': Path('artifacts/v513/dev'), 'test': Path('artifacts/v513/test')}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def scaled(motion, ratio):
    """Constant-velocity motion: the relative pose with its rotation vector and translation times ratio."""
    from scipy.spatial.transform import Rotation
    from v5.odometry import rigid
    return rigid(Rotation.from_matrix(motion[:3, :3]).as_rotvec() * ratio, motion[:3, 3] * ratio)


def procedure_f(prev_grid, cur, src, model, guess):
    """The frozen V5.9 arm F for one pair: BEV seed, ICP, inlier check, heading retries. (step, fraction, how)"""
    from v5.odometry import align
    from v5.odom56 import seed
    try:
        step, _, frac, _ = align(src, model, seed(prev_grid, cur, guess), iterations=ITERATIONS)
    except ValueError:
        return guess, 0.0, 'error'
    if frac >= S_STAR:
        return step, float(frac), 'seed'
    best, best_frac = None, -1.0
    for deg in RETRY_DEG:
        try:
            s2, _, f2, _ = align(src, model, seed(prev_grid, cur, guess @ rotz(deg)), iterations=ITERATIONS)
        except ValueError:
            continue
        if f2 > best_frac:
            best, best_frac = s2, f2
    if best is not None and best_frac >= S_STAR:
        return best, float(best_frac), 'retry'
    return guess, float(frac), 'guess'


def direct(src, model, init, iterations=ITERATIONS):
    from v5.odometry import align
    try:
        step, _, frac, _ = align(src, model, init, iterations=iterations)
        return step, float(frac)
    except ValueError:
        return init, 0.0


def track(model, sweeps, times, t0, velocity):
    """Pose of each sweep in the previous keyframe's frame. velocity: motion per second at t0 or None (at rest).
    Returns the constant-velocity prediction function for later times."""
    last, last_t = np.eye(4), t0
    v = velocity
    for src, t in zip(sweeps, times):
        init = last if v is None else last @ scaled(v, t - last_t)
        pose, frac = direct(src, model, init, SWEEP_ITERATIONS)
        if frac < S_STAR:
            pose = init
        v = scaled(np.linalg.inv(last) @ pose, 1.0 / (t - last_t))
        last, last_t = pose, t
    return lambda t: last if v is None else last @ scaled(v, t - last_t)


def scene_arms(keys, times, sweeps, sweep_times, arms, p):
    """keys: keyframe points; sweeps[k], sweep_times[k]: reduced sweeps between keyframes k and k+1 (or None)."""
    from v5.odometry import voxel, target
    from v5.odom56 import grid
    res = {a: dict(relative=[], support=[], how=[], seconds=[]) for a in arms}
    rel = {a: [] for a in arms}
    prev_grid, model = grid(keys[0]), None
    for k in range(len(keys) - 1):
        t0 = time.perf_counter()
        try:
            model = target(voxel(keys[k], VOXEL_TARGET))
        except ValueError:
            model = None
        cur, src, dt = keys[k + 1], voxel(keys[k + 1], VOXEL_SOURCE), times[k + 1] - times[k]
        g = grid(cur)
        shared = time.perf_counter() - t0
        for a in arms:
            t0 = time.perf_counter()
            last = rel[a][-1] if k else None
            guess = np.eye(4) if last is None else scaled(last, dt / (times[k] - times[k - 1]))
            if model is None:
                step, frac, how = guess, 0.0, 'error'
            else:
                how = None
                if a == 'P' and last is not None:
                    step, frac = direct(src, model, guess)
                    how = 'prior'
                elif a == 'S':
                    v = None if last is None else scaled(last, 1.0 / (times[k] - times[k - 1]))
                    step, frac = direct(src, model, track(model, sweeps[k], sweep_times[k], times[k], v)(times[k + 1]))
                    how = 'sweeps'
                if how is None or frac < p:
                    step, frac, how = procedure_f(prev_grid, cur, src, model, guess)
            rel[a].append(step)
            r = res[a]
            r['relative'].append(np.round(step, 9).tolist())
            r['support'].append(round(frac, 4))
            r['how'].append(how)
            r['seconds'].append(round(time.perf_counter() - t0 + shared, 4))
        prev_grid = g
    return res


def load_scene(root, name, s, sweeps):
    from v5.scans513 import scan_path
    keys, times, sw, st = [], [], [], []
    for x in s['stream']:
        t = x['us'] / 1e6
        if x['key']:
            keys.append(np.load(scan_path(root, name, x['us'])).astype(float))
            times.append(t)
            sw.append([])
            st.append([])
        elif sweeps:
            sw[-1].append(np.load(scan_path(root, name, x['us'])).astype(float))
            st[-1].append(t)
    return keys, times, sw, st


def job(args):
    root, name, s, arms, p = args
    return name, scene_arms(*load_scene(root, name, s, 'S' in arms), arms, p)


def part08_index():
    """Part 08 (keyframes only) in the stream format, scans filtered from the V4.5 scan.npz files."""
    from v4.frames45 import Calibration
    from v4.audit import transform
    from v5.eval58 import manifest_rows
    from v5.odometry import apply
    from v5.scans513 import scan_path, write_json
    base, root = Path('artifacts/v41'), SPLITS['dev08']
    cal = Calibration(base)
    desc = {r['name']: r['description'] for r in json.loads((base / 'meta/scene.json').read_bytes())}
    scenes = {}
    for r in manifest_rows(base):
        L = cal.rows(r['sample_token'])['LIDAR_TOP']
        c, pose = cal.cal[L['calibrated_sensor_token']], cal.poses[L['ego_pose_token']]
        s = scenes.setdefault(r['scene'], dict(part=8, log='', description=desc[r['scene']], stream=[], reference=[]))
        s['stream'].append(dict(us=L['timestamp'], key=True, token=r['sample_token']))
        s['reference'].append(dict(translation=pose['translation'], rotation=pose['rotation']))
        f = scan_path(root, r['scene'], L['timestamp'])
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            src = next(q for q in (Path(f'artifacts/v45/{d}/v57') / r['sample_token'] / 'scan.npz'
                                   for d in ('dev', 'test')) if q.exists())
            with np.load(src) as z:
                raw = z['points'].astype(float)
            n = np.linalg.norm(raw, axis=1)
            np.save(f, apply(transform(c), raw[(n > R_MIN) & (n < R_MAX)]).astype('<f4'))
    write_json(root / 'index.json', dict(scenes=scenes, skipped={}))


def folder(root, p, sweep=False):
    return root / f"{'sweep' if sweep else 'odom'}513_p{p:.2f}"


def run(split, p, workers=3, budget=None, arms=None, sweep=False):
    root = SPLITS[split]
    if split == 'dev08' and not (root / 'index.json').exists():
        part08_index()
    index = json.loads((root / 'index.json').read_bytes())['scenes']
    arms = arms or (('F', 'P') if split == 'dev08' else ('F', 'P', 'S'))
    parts = folder(root, p, sweep)
    parts.mkdir(parents=True, exist_ok=True)
    todo = [(root, n, s, arms, p) for n, s in index.items() if not (parts / f'{n}.json').exists()]
    print(f'{len(index) - len(todo)} scenes done, {len(todo)} to run', flush=True)
    start = time.perf_counter()
    from concurrent.futures import wait, FIRST_COMPLETED
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = set()
        while todo or pending:
            while todo and len(pending) < workers and (budget is None or time.perf_counter() - start < budget):
                pending.add(pool.submit(job, todo.pop(0)))
            if not pending:
                break
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                name, res = f.result()
                tmp = parts / f'{name}.part'
                tmp.write_text(json.dumps(dict(p=p, arms=res)), encoding='utf8', newline='\n')
                tmp.replace(parts / f'{name}.json')
                print(name, {a: {h: r['how'].count(h) for h in sorted(set(r['how']))} for a, r in res.items()}, flush=True)
    left = sum(not (parts / f'{n}.json').exists() for n in index)
    print('complete' if not left else f'{left} scenes left; run again to continue', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(SPLITS))
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--budget', type=float)
    a = p.parse_args()
    if a.sweep:
        check(a.split is None, 'The sweep always uses both development parts')
        for split in ('dev08', 'dev'):
            for p_try in CANDIDATES:
                print(split, p_try, flush=True)
                run(split, p_try, a.workers, a.budget, ('F', 'P') if p_try == CANDIDATES[0] else ('P',), True)
        return
    check(a.split is not None, '--split or --sweep is required')
    if a.split == 'test':
        from v5.eval513 import verify_freeze
        verify_freeze()
    run(a.split, P_STAR, a.workers, a.budget)


if __name__ == '__main__':
    main()
