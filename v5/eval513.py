"""V5.13 evaluation (v5/v513.md 5-6): gross failures, "not moving" failures, clipped RPE, drift, and the decisions.

    python -m v5.eval513 --sweep                 # p* choice on parts 08 + 05 (development only)
    python -m v5.eval513 --split dev             # both development parts with the frozen p*
    python -m v5.eval513 --split test
    python -m v5.eval513 --freeze

Reference poses are read here only, to score.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np

FAIL_M, FAIL_DEG, CLIP, MIN_PATH = 0.5, 1.0, 1.0, 20.0
STUCK_MIN = 1.0            # a "not moving" failure needs at least this much reference motion, m
GUARD = 0.005              # clipped RPE margin on the dry part, m
DRY_PART = 3
SEED, DRAWS = 513, 10000
FREEZE = Path('results/v513_freeze.json')
FROZEN_FILES = ('scans513', 'odom513', 'eval513')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def freeze_hashes():
    from v5.eval58 import text_sha
    here = Path(__file__).parent
    return {n: text_sha(here / f'{n}.py') for n in FROZEN_FILES}


def verify_freeze(path=FREEZE):
    from v5 import eval59
    eval59.verify_freeze()               # arm F's settings and helpers are unchanged
    check(Path(path).exists(), f'{path} missing: the V5.13 parameters are not frozen')
    want, got = json.loads(Path(path).read_bytes())['scripts'], freeze_hashes()
    bad = [n for n in FROZEN_FILES if want.get(n) != got[n]]
    check(not bad, 'Changed after the freeze: ' + ', '.join(f'v5/{n}.py' for n in bad))
    return got


def write_freeze(path=FREEZE):
    from v5 import odom513
    check(odom513.P_STAR is not None, 'Set P_STAR first')
    d = dict(scripts=freeze_hashes(), p_star=odom513.P_STAR,
             note='v5/v513.md 8: frozen on parts 08 and 05 before any part-03 or part-06 scan was read')
    Path(path).write_text(json.dumps(d, indent=2) + '\n', encoding='utf8', newline='\n')
    return d


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def planar(pose):
    from v4.audit import transform
    T = transform(pose)
    return T[:2, 3], math.atan2(T[1, 0], T[0, 0])


def scene_rows(name, s, arms):
    """One row per keyframe pair with every arm's errors, and per-arm end-point drift of the scene."""
    ref = [planar(p) for p in s['reference']]
    rows, drift = [], {}
    path = sum(float(np.linalg.norm(b[0] - a[0])) for a, b in zip(ref, ref[1:]))
    for k, (a, b) in enumerate(zip(ref, ref[1:])):
        c, si = math.cos(a[1]), math.sin(a[1])
        d = np.array([[c, si], [-si, c]]) @ (b[0] - a[0])
        dy = wrap(b[1] - a[1])
        r = dict(scene=name, part=s['part'], rain='rain' in s['description'].lower(), pair=k,
                 ref_m=float(np.linalg.norm(d)))
        for arm, v in arms.items():
            T = np.asarray(v['relative'][k])
            e = float(np.linalg.norm(T[:2, 3] - d))
            y = abs(math.degrees(wrap(math.atan2(T[1, 0], T[0, 0]) - dy)))
            fail = e > FAIL_M or y > FAIL_DEG
            r.update({f'{arm}_e': e, f'{arm}_yaw': y, f'{arm}_fail': fail,
                      f'{arm}_stuck': bool(fail and y < FAIL_DEG and r['ref_m'] >= STUCK_MIN
                                           and np.linalg.norm(T[:2, 3]) < 0.5 * r['ref_m']),
                      f'{arm}_how': v['how'][k], f'{arm}_support': v['support'][k], f'{arm}_s': v['seconds'][k]})
        rows.append(r)
    for arm, v in arms.items():
        T = np.eye(4)
        for step in v['relative']:
            T = T @ np.asarray(step)
        c, si = math.cos(ref[0][1]), math.sin(ref[0][1])
        end = np.array([[c, si], [-si, c]]) @ (ref[-1][0] - ref[0][0])
        drift[arm] = 100 * float(np.linalg.norm(T[:2, 3] - end)) / path if path >= MIN_PATH else None
    return rows, drift


def load(split, p, tuning=False):
    from v5.odom513 import SPLITS, folder
    root = SPLITS[split]
    index = json.loads((root / 'index.json').read_bytes())['scenes']
    rows, drift = [], {}
    for name, s in index.items():
        f = folder(root, p, tuning) / f'{name}.json'
        check(f.exists(), f'{f} missing')
        r, d = scene_rows(name, s, json.loads(f.read_bytes())['arms'])
        rows += r
        drift[name] = d
    return rows, drift


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def bootstrap(diff, scene, seed=SEED, draws=DRAWS):
    """Pair-weighted mean with a scene-resampling 95% interval."""
    groups = sorted(set(scene))
    scene = np.array(scene)
    sums = np.array([diff[scene == g].sum() for g in groups])
    n = np.array([(scene == g).sum() for g in groups], float)
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    b = sums[pick].sum(1) / n[pick].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(diff=float(sums.sum() / n.sum()), lo=float(lo), hi=float(hi))


def summary(rows, drift, arm, stratum):
    names = {r['scene'] for r in rows}
    d = [drift[s][arm] for s in names if drift[s].get(arm) is not None]
    return dict(stratum=stratum, arm=arm, scenes=len(names), pairs=len(rows), failures=int(col(rows, f'{arm}_fail').sum()),
                failure_scenes=len({r['scene'] for r in rows if r[f'{arm}_fail']}),
                not_moving=int(col(rows, f'{arm}_stuck').sum()),
                failure_rate=float(col(rows, f'{arm}_fail').mean()),
                rpe_clipped=float(np.minimum(col(rows, f'{arm}_e'), CLIP).mean()),
                e_median=float(np.median(col(rows, f'{arm}_e'))), e_p95=float(np.percentile(col(rows, f'{arm}_e'), 95)),
                yaw_p95=float(np.percentile(col(rows, f'{arm}_yaw'), 95)),
                drift_pct_median=float(np.median(d)) if d else None,
                seconds_per_pair=float(col(rows, f'{arm}_s').mean()))


def strata(rows):
    out = {'all': rows}
    for p in sorted({r['part'] for r in rows}):
        out[f'part{p:02}'] = [r for r in rows if r['part'] == p]
    out['rain'] = [r for r in rows if r['rain']]
    out['dry'] = [r for r in rows if not r['rain']]
    return {k: v for k, v in out.items() if v}


def compare(rows, a, b, stratum):
    scene = [r['scene'] for r in rows]
    f = bootstrap(col(rows, f'{a}_fail') - col(rows, f'{b}_fail'), scene)
    e = bootstrap(np.minimum(col(rows, f'{a}_e'), CLIP) - np.minimum(col(rows, f'{b}_e'), CLIP), scene)
    return dict(stratum=stratum, a=a, b=b, failure_diff=f['diff'], failure_lo=f['lo'], failure_hi=f['hi'],
                rpe_diff=e['diff'], rpe_lo=e['lo'], rpe_hi=e['hi'],
                fixed=sum(r[f'{b}_fail'] and not r[f'{a}_fail'] for r in rows),
                broken=sum(r[f'{a}_fail'] and not r[f'{b}_fail'] for r in rows))


def decide(comparisons):
    """The pre-registered decisions (v5/v513.md 6) from the 'all' and dry-part comparison rows."""
    get = {(c['stratum'], c['a'], c['b']): c for c in comparisons}
    dry = f'part{DRY_PART:02}'
    out = {}
    for name, a, b, guard in (('D1', 'P', 'F', True), ('D2', 'S', 'F', True), ('D3', 'S', 'P', False)):
        c = get['all', a, b]
        ok = c['failure_hi'] < 0
        d = dict(a=a, b=b, failure_diff=c['failure_diff'], lo=c['failure_lo'], hi=c['failure_hi'], fewer_failures=bool(ok))
        if guard:
            g = get[dry, a, b]
            d.update(guard_rpe_diff=g['rpe_diff'], guard_hi=g['rpe_hi'], guard_ok=bool(g['rpe_hi'] < GUARD))
            ok = ok and g['rpe_hi'] < GUARD
        d.update(holds=bool(ok), conclusion='fewer gross failures' if ok else 'no evidence')
        out[name] = d
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})


def sweep(results=Path('results')):
    from v5.odom513 import CANDIDATES
    out = []
    for p in CANDIDATES:
        rows = load('dev08', p, True)[0] + load('dev', p, True)[0]
        for arm in ('F', 'P'):
            if arm == 'P' or p == CANDIDATES[0]:
                out.append(dict(arm=arm, p=None if arm == 'F' else p, failures=int(col(rows, f'{arm}_fail').sum()),
                                not_moving=int(col(rows, f'{arm}_stuck').sum()),
                                rpe_clipped=float(np.minimum(col(rows, f'{arm}_e'), CLIP).mean()),
                                fallback=sum(r[f'{arm}_how'] not in ('prior',) and r['pair'] > 0 for r in rows) if arm == 'P' else None))
    write_csv(results / 'v513_dev_sweep.csv', out)
    for r in out:
        print(r)
    best = min((r for r in out if r['arm'] == 'P'), key=lambda r: (r['failures'], round(r['rpe_clipped'], 9), r['p']))
    print('selected p*:', best['p'])
    return best['p']


def evaluate(split, results=Path('results')):
    from v5.odom513 import P_STAR
    from v5.eval58 import text_sha
    if split == 'dev':
        ra, da = load('dev08', P_STAR)
        rb, db = load('dev', P_STAR)
        sets = [('dev08', ra, da, ('F', 'P')), ('dev05', rb, db, ('F', 'P', 'S'))]
        rows = ra + rb
        sets.append(('dev', rows, {**da, **db}, ('F', 'P')))
    else:
        rows, drift = load('test', P_STAR)
        sets = [(k, v, drift, ('F', 'P', 'S')) for k, v in strata(rows).items()]
    summaries = [summary(r, d, a, name) for name, r, d, arms in sets for a in arms]
    comparisons = [compare(r, a, b, name) for name, r, d, arms in sets
                   for a, b in (('P', 'F'), ('S', 'F'), ('S', 'P')) if a in arms]
    review = dict(split=split, p_star=P_STAR, scripts={n: text_sha(Path(__file__).with_name(f'{n}.py')) for n in FROZEN_FILES},
                  summary=summaries, comparisons=comparisons,
                  decisions=decide(comparisons) if split == 'test' else 'development only, no decision')
    write_csv(results / f'v513_{split}_pairs.csv', rows)
    write_csv(results / f'v513_{split}_summary.csv', summaries)
    write_csv(results / f'v513_{split}_comparisons.csv', comparisons)
    (results / f'v513_{split}_review.json').write_text(json.dumps(review, indent=2, allow_nan=False) + '\n',
                                                       encoding='utf8', newline='\n')
    return review


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=('dev', 'test'))
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--results', type=Path, default=Path('results'))
    a = p.parse_args()
    if a.freeze:
        print(json.dumps(write_freeze(), indent=2))
        return
    if a.sweep:
        sweep(a.results)
        return
    check(a.split is not None, '--split is required')
    if a.split == 'test':
        verify_freeze()
    r = evaluate(a.split, a.results)
    for s in r['summary']:
        print(f"{s['stratum']:7} {s['arm']}: failures {s['failures']}/{s['pairs']} in {s['failure_scenes']} scenes, "
              f"not moving {s['not_moving']}, RPEc {s['rpe_clipped']:.4f}, median {s['e_median']:.4f} m, "
              f"drift {s['drift_pct_median']:.3f}%, {s['seconds_per_pair']:.3f} s")
    for c in r['comparisons']:
        print(f"{c['stratum']:7} {c['a']}-{c['b']}: failures {c['failure_diff']:+.4f} [{c['failure_lo']:+.4f}, "
              f"{c['failure_hi']:+.4f}] fixed {c['fixed']} broken {c['broken']}  RPEc {c['rpe_diff']:+.4f} "
              f"[{c['rpe_lo']:+.4f}, {c['rpe_hi']:+.4f}]")
    print('decisions:', json.dumps(r['decisions'], indent=1))


if __name__ == '__main__':
    main()
