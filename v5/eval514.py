"""V5.14 evaluation (v5/v514.md 4-5) with the V5.13 scoring functions.

    python -m v5.eval514 --sweep
    python -m v5.eval514 --split dev
    python -m v5.eval514 --split test
    python -m v5.eval514 --freeze

Reference poses are read here only, to score.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from v5 import eval513 as e

SEED, GUARD = 514, 0.005
FREEZE = Path('results/v514_freeze.json')
FROZEN_FILES = ('scans514', 'odom514', 'eval514')
PAIRS = (('V', 'F'), ('K', 'F'), ('S', 'F'), ('V', 'S'), ('K', 'V'))


def freeze_hashes():
    from v5.eval58 import text_sha
    return {n: text_sha(Path(__file__).with_name(f'{n}.py')) for n in FROZEN_FILES}


def verify_freeze(path=FREEZE):
    e.verify_freeze()                       # V5.13 (and through it V5.9, V5.8) unchanged
    e.check(Path(path).exists(), f'{path} missing: the V5.14 parameters are not frozen')
    want, got = json.loads(Path(path).read_bytes())['scripts'], freeze_hashes()
    bad = [n for n in FROZEN_FILES if want.get(n) != got[n]]
    e.check(not bad, 'Changed after the freeze: ' + ', '.join(f'v5/{n}.py' for n in bad))
    return got


def write_freeze(path=FREEZE):
    from v5 import odom514
    e.check(odom514.MARGIN is not None, 'Set MARGIN first')
    d = dict(scripts=freeze_hashes(), margin=odom514.MARGIN,
             note='v5/v514.md 8: frozen on parts 05, 03 and 06 before any part-02, 04 or 07 scan was read')
    Path(path).write_text(json.dumps(d, indent=2) + '\n', encoding='utf8', newline='\n')
    return d


def disagree(a, b):
    """Motions differing by more than the gross-failure limits."""
    a, b = np.asarray(a), np.asarray(b)
    yaw = math.atan2(a[1, 0], a[0, 0]) - math.atan2(b[1, 0], b[0, 0])
    return bool(np.linalg.norm(a[:2, 3] - b[:2, 3]) > e.FAIL_M or abs(math.degrees(e.wrap(yaw))) > e.FAIL_DEG)


def load(split, margin, tuning=False):
    from v5.odom514 import folder, scenes_of
    rows, drift = [], {}
    for name, (_, s) in scenes_of(split).items():
        f = folder(split, margin, tuning) / f'{name}.json'
        e.check(f.exists(), f'{f} missing')
        arms = json.loads(f.read_bytes())['arms']
        r, drift[name] = e.scene_rows(name, s, arms)
        for a in ('S', 'K', 'V'):
            if a in arms and 'F' in arms:
                for k, row in enumerate(r):
                    row[f'{a}_flag'] = disagree(arms[a]['relative'][k], arms['F']['relative'][k])
        rows += r
    return rows, drift


def compare(rows, a, b, stratum):
    scene = [r['scene'] for r in rows]
    clip = lambda x: np.minimum(e.col(rows, f'{x}_e'), e.CLIP)
    f = e.bootstrap(e.col(rows, f'{a}_fail') - e.col(rows, f'{b}_fail'), scene, SEED)
    q = e.bootstrap(clip(a) - clip(b), scene, SEED)
    net = {}
    for r in rows:
        net[r['scene']] = net.get(r['scene'], 0) + r[f'{a}_fail'] - r[f'{b}_fail']
    return dict(stratum=stratum, a=a, b=b, failure_diff=f['diff'], failure_lo=f['lo'], failure_hi=f['hi'],
                rpe_diff=q['diff'], rpe_lo=q['lo'], rpe_hi=q['hi'],
                fixed=sum(r[f'{b}_fail'] and not r[f'{a}_fail'] for r in rows),
                broken=sum(r[f'{a}_fail'] and not r[f'{b}_fail'] for r in rows),
                scenes_better=sum(v < 0 for v in net.values()), scenes_worse=sum(v > 0 for v in net.values()))


def decide(comparisons):
    get = {(c['a'], c['b']): c for c in comparisons if c['stratum'] == 'all'}
    out = {}
    for name, a in (('D1', 'V'), ('D2', 'K')):
        c = get[a, 'F']
        ok, guard = c['failure_hi'] < 0, c['rpe_hi'] < GUARD
        out[name] = dict(a=a, b='F', failure_diff=c['failure_diff'], lo=c['failure_lo'], hi=c['failure_hi'],
                         guard_hi=c['rpe_hi'], guard_ok=bool(guard), holds=bool(ok and guard),
                         conclusion='fewer gross failures' if ok and guard else 'no evidence')
    return out


def flags(rows, a):
    """How well disagreement with F marks the arm's remaining failures (descriptive)."""
    return dict(arm=a, flagged=sum(r[f'{a}_flag'] for r in rows), failures=sum(r[f'{a}_fail'] for r in rows),
                failures_flagged=sum(r[f'{a}_flag'] and r[f'{a}_fail'] for r in rows))


def sweep(results=Path('results')):
    from v5.odom514 import MARGINS
    out = []
    for m in MARGINS:
        rows, _ = load('dev', m, True)
        out.append(dict(margin=m, failures=int(e.col(rows, 'K_fail').sum()), not_moving=int(e.col(rows, 'K_stuck').sum()),
                        rpe_clipped=float(np.minimum(e.col(rows, 'K_e'), e.CLIP).mean()),
                        default=sum(r['K_how'] == 'prior' for r in rows)))
        print(out[-1])
    e.write_csv(results / 'v514_dev_sweep.csv', out)
    best = min(out, key=lambda r: (r['failures'], round(r['rpe_clipped'], 9), -r['margin']))
    print('selected margin:', best['margin'])
    return best['margin']


def evaluate(split, results=Path('results')):
    from v5.odom514 import MARGIN
    rows, drift = load(split, MARGIN)
    groups = {'all': rows}
    for p in sorted({r['part'] for r in rows}):
        groups[f'part{p:02}'] = [r for r in rows if r['part'] == p]
    summaries = [e.summary(r, drift, a, n) for n, r in groups.items() for a in ('F', 'S', 'K', 'V')]
    comparisons = [compare(r, a, b, n) for n, r in groups.items() for a, b in PAIRS]
    review = dict(split=split, margin=MARGIN, scripts=freeze_hashes(), summary=summaries, comparisons=comparisons,
                  flags=[flags(rows, a) for a in ('S', 'K', 'V')],
                  decisions=decide(comparisons) if split == 'test' else 'development only, no decision')
    e.write_csv(results / f'v514_{split}_pairs.csv', rows)
    e.write_csv(results / f'v514_{split}_summary.csv', summaries)
    e.write_csv(results / f'v514_{split}_comparisons.csv', comparisons)
    (results / f'v514_{split}_review.json').write_text(json.dumps(review, indent=2, allow_nan=False) + '\n',
                                                       encoding='utf8', newline='\n')
    return review


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=('dev', 'test'))
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--freeze', action='store_true')
    a = p.parse_args()
    if a.freeze:
        print(json.dumps(write_freeze(), indent=2))
        return
    if a.sweep:
        sweep()
        return
    e.check(a.split is not None, '--split is required')
    if a.split == 'test':
        verify_freeze()
    r = evaluate(a.split)
    for s in r['summary']:
        print(f"{s['stratum']:7} {s['arm']}: failures {s['failures']}/{s['pairs']} in {s['failure_scenes']} of {s['scenes']} "
              f"scenes, not moving {s['not_moving']}, RPEc {s['rpe_clipped']:.4f}, median {s['e_median']:.4f} m, "
              f"drift {s['drift_pct_median']:.3f}%, {s['seconds_per_pair']:.3f} s")
    for c in r['comparisons']:
        print(f"{c['stratum']:7} {c['a']}-{c['b']}: failures {c['failure_diff']:+.4f} [{c['failure_lo']:+.4f}, "
              f"{c['failure_hi']:+.4f}] fixed {c['fixed']} broken {c['broken']} scenes +{c['scenes_better']} -{c['scenes_worse']}"
              f"  RPEc {c['rpe_diff']:+.4f} [{c['rpe_lo']:+.4f}, {c['rpe_hi']:+.4f}]")
    for f in r['flags']:
        print('flags', f)
    print('decisions:', json.dumps(r['decisions'], indent=1))


if __name__ == '__main__':
    main()
