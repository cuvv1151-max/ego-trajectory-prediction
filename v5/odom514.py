"""V5.14 odometry arms (v5/v514.md 3): F, S (V5.13), K and V (candidates chosen by elevated-point overlap).

    python -m v5.odom514 --sweep             # K for every margin on the development parts
    python -m v5.odom514 --split dev         # parts 05, 03, 06: F, S, K, V
    python -m v5.odom514 --split test        # parts 02, 04, 07

No reference pose is read here.
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from v5.odom513 import P_STAR, check, direct, load_scene, procedure_f, scaled, track
from v5.odom59 import VOXEL_SOURCE, VOXEL_TARGET, rotz

MARGINS = (0.0, 0.02, 0.05)
MARGIN = 0.05                                 # chosen on the development parts (v5/v514.md 8)
Z_MIN, NEAR, VOXEL_HIGH = 0.5, 0.4, 0.2      # elevated points: height, neighbour distance, reference voxel (m)
PEAKS, SEPARATION = 3, 3                      # BEV peaks kept; cells of 0.4 m between them
START_DEG, START_SPEED = 8, 10.0              # first pair only
OUT = Path('artifacts/v514')
ROOTS = {'dev': (Path('artifacts/v513/dev'), Path('artifacts/v513/test')), 'test': (OUT / 'test',)}


def elevated(points):
    """Search tree of a keyframe's elevated points, or None."""
    from v5.odometry import voxel
    high = points[points[:, 2] > Z_MIN]
    return cKDTree(voxel(high, VOXEL_HIGH)) if len(high) >= 50 else None


def overlap(tree, src, step):
    """Share of the elevated source points with an elevated previous point within NEAR after the motion."""
    from v5.odometry import apply
    high = src[src[:, 2] > Z_MIN]
    if tree is None or len(high) < 50:
        return 0.0
    d, _ = tree.query(apply(step, high), distance_upper_bound=NEAR)
    return float(np.isfinite(d).mean())


def bev_seeds(prev_grid, cur, guess, n=PEAKS):
    """The n highest separated BEV correlation peaks around the guess (the first is v5/odom56.py seed)."""
    from v5.odom56 import grid
    from v5.odometry import apply
    score = np.fft.irfft2(prev_grid * grid(apply(guess, cur)).conj(), s=(256, 256))
    shifts = np.arange(-22, 23)
    peak = score[np.ix_(shifts, shifts)].copy()
    out = []
    for _ in range(n):
        i, j = np.unravel_index(peak.argmax(), peak.shape)
        if peak[i, j] < 10:
            break
        init = guess.copy()
        init[:2, 3] += .4 * shifts[[i, j]]
        out.append(init)
        peak[max(i - SEPARATION + 1, 0):i + SEPARATION, max(j - SEPARATION + 1, 0):j + SEPARATION] = -np.inf
    return out


def choose(cands, tree, src, margin):
    """cands: (name, step), the default first. The best overlap wins if it beats the default by more than margin."""
    s = [overlap(tree, src, c[1]) for c in cands]
    k = int(np.argmax(s))
    if s[k] <= s[0] + margin:
        k = 0
    return cands[k][1], s[k], cands[k][0]


def scene_arms(keys, times, sweeps, sweep_times, arms, margin):
    from v5.odometry import voxel, target
    from v5.odom56 import grid
    res = {a: dict(relative=[], support=[], how=[], seconds=[]) for a in arms}
    rel = {a: [] for a in arms}
    prev_grid = grid(keys[0])
    for k in range(len(keys) - 1):
        t0 = time.perf_counter()
        try:
            model = target(voxel(keys[k], VOXEL_TARGET))
        except ValueError:
            model = None
        cur, src, dt = keys[k + 1], voxel(keys[k + 1], VOXEL_SOURCE), times[k + 1] - times[k]
        g = grid(cur)
        shared = time.perf_counter() - t0
        tree = elevated(keys[k]) if {'K', 'V'} & set(arms) else None
        for a in arms:
            t0 = time.perf_counter()
            last = rel[a][-1] if k else None
            guess = np.eye(4) if last is None else scaled(last, dt / (times[k] - times[k - 1]))
            speed = None if last is None else scaled(last, 1.0 / (times[k] - times[k - 1]))
            sweep = lambda v: direct(src, model, track(model, sweeps[k], sweep_times[k], times[k], v)(times[k + 1]))
            if model is None:
                step, value, how = guess, 0.0, 'error'
            elif a == 'F':
                step, value, how = procedure_f(prev_grid, cur, src, model, guess)
            elif a == 'S':
                step, value = sweep(speed)
                how = 'sweeps'
                if value < P_STAR:
                    step, value, how = procedure_f(prev_grid, cur, src, model, guess)
            else:
                f = ('f', procedure_f(prev_grid, cur, src, model, guess)[0])
                cands = [('prior', direct(src, model, guess)[0]), f] if last is not None else [f]
                cands += [('peak', direct(src, model, i)[0]) for i in bev_seeds(prev_grid, cur, guess)[1:]]
                if last is None:
                    cands += [('turn', direct(src, model, i)[0]) for deg in (-START_DEG, START_DEG)
                              for i in bev_seeds(prev_grid, cur, rotz(deg))]
                if a == 'V':
                    first = [('sweeps', sweep(speed)[0])]
                    if last is None:
                        v = np.eye(4)
                        v[0, 3] = START_SPEED
                        first.append(('fast', sweep(v)[0]))
                    cands = first + cands
                step, value, how = choose(cands, tree, src, margin)
            rel[a].append(step)
            r = res[a]
            r['relative'].append(np.round(step, 9).tolist())
            r['support'].append(round(float(value), 4))
            r['how'].append(how)
            r['seconds'].append(round(time.perf_counter() - t0 + shared, 4))
        prev_grid = g
    return res


def job(args):
    root, name, s, arms, margin = args
    return name, scene_arms(*load_scene(root, name, s, bool({'S', 'V'} & set(arms))), arms, margin)


def folder(split, margin, sweep=False):
    return OUT / split / f"{'sweep' if sweep else 'odom'}514_m{margin:.2f}"


def scenes_of(split):
    out = {}
    for root in ROOTS[split]:
        out.update({n: (root, s) for n, s in json.loads((root / 'index.json').read_bytes())['scenes'].items()})
    return out


def run(split, margin, workers=3, budget=None, arms=('F', 'S', 'K', 'V'), sweep=False):
    parts = folder(split, margin, sweep)
    parts.mkdir(parents=True, exist_ok=True)
    index = scenes_of(split)
    todo = [(root, n, s, arms, margin) for n, (root, s) in index.items() if not (parts / f'{n}.json').exists()]
    print(f'{len(index) - len(todo)} scenes done, {len(todo)} to run', flush=True)
    start, done = time.perf_counter(), len(index) - len(todo)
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
                tmp.write_text(json.dumps(dict(margin=margin, arms=res)), encoding='utf8', newline='\n')
                tmp.replace(parts / f'{name}.json')
                done += 1
                if done % 20 == 0:
                    print(done, 'of', len(index), 'scenes', flush=True)
    print('complete' if done == len(index) else f'{len(index) - done} scenes left; run again to continue', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(ROOTS))
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--budget', type=float)
    a = p.parse_args()
    if a.sweep:
        check(a.split is None, 'The sweep always uses the development parts')
        for m in MARGINS:
            print('margin', m, flush=True)
            run('dev', m, a.workers, a.budget, ('K',), True)
        return
    check(a.split is not None, '--split or --sweep is required')
    check(MARGIN is not None, 'MARGIN not frozen')
    if a.split == 'test':
        from v5.eval514 import verify_freeze
        verify_freeze()
    run(a.split, MARGIN, a.workers, a.budget)


if __name__ == '__main__':
    main()
