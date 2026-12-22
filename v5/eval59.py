"""V5.9-5.11 evaluation (v5/v59.md 6): pair errors against the reference poses, failure rate, clipped RPE, drift,
retained points, time, downstream moving/static classification, and the three pre-registered decisions.

    python -m v5.eval59 --split dev --sweep     # threshold choice from the sweep (development only)
    python -m v5.eval59 --split dev
    python -m v5.eval59 --split test
    python -m v5.eval59 --freeze                # results/v59_freeze.json (development only)

The reference poses are read here only to score.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from v5 import track58 as tk

FAIL_M, FAIL_DEG, CLIP = 0.5, 1.0, 1.0
MIN_PATH = 20.0
SEED, DRAWS = 59, 10000
ARMS = ('I', 'F', 'A', 'M')
SPLITS = {'dev': dict(base=Path('artifacts/v41'), out=Path('artifacts/v59/dev'),
                      annotations=Path('artifacts/v45/part08_annotations.json'),
                      objects=[Path('artifacts/v45/dev/objects_vehicles.json'),
                               Path('artifacts/v45/test/objects_vehicles.json')]),
          'test': dict(base=Path('artifacts/v59/base'), out=Path('artifacts/v59/test'),
                       annotations=Path('artifacts/v59/base/annotations.json'),
                       objects=[Path('artifacts/v59/test/objects_vehicles.json')])}
FREEZE = Path('results/v59_freeze.json')
FROZEN_FILES = ('points59', 'odom59', 'eval59', 'prepare59', 'frames59')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


# ---------- freeze ----------

def freeze_hashes():
    from v5.eval58 import text_sha
    here = Path(__file__).parent
    return {n: text_sha(here / f'{n}.py') for n in FROZEN_FILES}


def verify_freeze(path=FREEZE):
    from v5 import eval58
    eval58.verify_freeze()                      # the V5.8 tracker and evaluation used here are unchanged
    check(Path(path).exists(), f'{path} missing: the V5.9 parameters are not frozen')
    want = json.loads(Path(path).read_bytes())['scripts']
    got = freeze_hashes()
    bad = [n for n in FROZEN_FILES if want.get(n) != got[n]]
    check(not bad, 'Changed after the freeze: ' + ', '.join(f'v5/{n}.py' for n in bad))
    return got


def write_freeze(path=FREEZE):
    """The development runs of V5.9 were made in a Linux VM on the user's computer (v5/v59.md 8), so their files are
    regenerated on the user's machine with the frozen code before the test; the freeze records the scripts and S_STAR."""
    from v5 import odom59
    check(odom59.S_STAR is not None, 'Set S_STAR first')
    data = dict(scripts=freeze_hashes(), s_star=odom59.S_STAR, retry_deg=list(odom59.RETRY_DEG),
                note='v5/v59.md 8: frozen on part 08 before any part-05 frame was read')
    Path(path).write_text(json.dumps(data, indent=2) + '\n', encoding='utf8', newline='\n')
    return data


# ---------- scoring ----------

def reference(split):
    from v4.frames45 import Calibration
    from v4.lead45 import ego_track
    from v5.eval58 import manifest_rows, test_scenes
    base = SPLITS[split]['base']
    rows = manifest_rows(base, test_scenes(base) if split == 'test' else None)
    order = {}
    for r in rows:
        order.setdefault(r['scene'], []).append(r['sample_token'])
    return order, ego_track(Calibration(base), rows)


def load_arm(path, order):
    data = json.loads(Path(path).read_bytes())
    scenes = data['scenes']
    check(set(scenes) == set(order), f'{path}: scenes differ')
    for s, toks in order.items():
        check(scenes[s]['tokens'] == toks, f'{path}: keyframes differ for {s}')
    return data


def motion(step):
    """2D motion (xy in the earlier vehicle frame, heading change) of a relative SE(3) pose."""
    T = np.asarray(step, float)
    return T[:2, 3], math.atan2(T[1, 0], T[0, 0])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def pair_table(order, ego, data):
    """One row per consecutive pair: errors of the arm's step against the reference step, plus diagnostics."""
    rows = []
    for s, toks in order.items():
        d = data['scenes'][s]
        for k, (a, b) in enumerate(zip(toks, toks[1:])):
            ref = tk.to_vehicle(ego[b][0], ego[a])[0]
            ref_yaw = wrap(ego[b][1] - ego[a][1])
            xy, yaw = motion(d['relative'][k])
            e_t = float(np.linalg.norm(xy - ref))
            e_y = abs(math.degrees(wrap(yaw - ref_yaw)))
            row = dict(scene=s, a=a, b=b, ref_m=float(np.linalg.norm(ref)), e_t=e_t, e_yaw=e_y,
                       fail=bool(e_t > FAIL_M or e_y > FAIL_DEG), clip=min(e_t, CLIP), support=d['support'][k],
                       failed=bool(d['failed'][k]), flagged=bool(d.get('flagged', [False] * len(toks))[k]),
                       seconds=d['seconds'][k] if isinstance(d['seconds'], list) else None,
                       kept=d['kept'][k] if 'kept' in d else 1.0)
            rej = d.get('rejected', [None] * len(toks))[k]
            if rej is not None:
                rxy, ryaw = motion(rej)
                row['rejected_fail'] = bool(np.linalg.norm(rxy - ref) > FAIL_M or
                                            abs(math.degrees(wrap(ryaw - ref_yaw))) > FAIL_DEG)
            rows.append(row)
    return rows


def scene_table(order, ego, data):
    """Per scene: reference path length, endpoint error and ATE after first-pose alignment only."""
    out = []
    for s, toks in order.items():
        odo = tk.compose(data['scenes'][s]['relative'])
        ref = np.array([tk.to_vehicle(ego[t][0], ego[toks[0]])[0] for t in toks])
        est = np.array([p[0] for p in odo])
        path = float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum())
        err = np.linalg.norm(est - ref, axis=1)
        out.append(dict(scene=s, path_m=path, endpoint_m=float(err[-1]), ate_m=float(np.sqrt((err ** 2).mean())),
                        drift_pct=100 * float(err[-1]) / path if path >= MIN_PATH else None))
    return out


def scene_bootstrap(values, scene, groups, seed=SEED, draws=DRAWS):
    """Pair-weighted mean of each column with a scene-resampling 95% interval."""
    idx = [np.flatnonzero(scene == g) for g in groups]
    sums = np.array([values[i].sum(0) for i in idx])
    counts = np.array([len(i) for i in idx], float)
    point = sums.sum(0) / counts.sum()
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    boot = sums[pick].sum(1) / np.maximum(counts[pick].sum(1), 1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi


def summary_row(arm, rows):
    e = np.array([r['e_t'] for r in rows])
    y = np.array([r['e_yaw'] for r in rows])
    fl = [r for r in rows if r['flagged']]
    out = dict(arm=arm, pairs=len(rows), failures=int(sum(r['fail'] for r in rows)),
               failure_rate=float(np.mean([r['fail'] for r in rows])), rpe_clipped=float(np.mean([r['clip'] for r in rows])),
               e_t_median=float(np.median(e)), e_t_p95=float(np.percentile(e, 95)), e_t_mean=float(e.mean()),
               e_yaw_median=float(np.median(y)), e_yaw_p95=float(np.percentile(y, 95)),
               exceptions=int(sum(r['failed'] for r in rows)), flagged=len(fl),
               flagged_rejected_failures=int(sum(r.get('rejected_fail', False) for r in fl)),
               kept_mean=float(np.mean([r['kept'] for r in rows])))
    secs = [r['seconds'] for r in rows if r['seconds'] is not None]
    out['seconds_per_pair'] = float(np.mean(secs)) if secs else None
    return out


# ---------- development: threshold choice ----------

def sweep(split='dev', results=Path('results'), out=None):
    from v5 import odom59
    order, ego = reference(split)
    out = Path(out or SPLITS[split]['out'])
    rows = []
    for name in ['I'] + [f'F{t:.2f}' for t in odom59.CANDIDATES]:
        r = summary_row(name, pair_table(order, ego, load_arm(out / f'sweep59_{name}.json', order)))
        r['threshold'] = None if name == 'I' else float(name[1:])
        rows.append(r)
    cands = [r for r in rows if r['threshold'] is not None]
    best = min(cands, key=lambda r: (r['failures'], round(r['rpe_clipped'], 9), r['threshold']))
    write_csv(results / f'v59_{split}_sweep.csv', rows)
    for r in rows:
        print(f"{r['arm']:6} failures {r['failures']:3} rate {r['failure_rate']:.4f} RPEc {r['rpe_clipped']:.4f} "
              f"flagged {r['flagged']:3} (rejected ICP failed {r['flagged_rejected_failures']})")
    print('selected threshold:', best['threshold'])
    return best['threshold'], rows


# ---------- full evaluation ----------

def write_csv(path, rows):
    from v5.eval58 import write_csv as w
    w(path, rows)


def downstream(split, arm_files):
    """Moving/static balanced accuracy of V5.8's arm O run on each odometry, paired with arm T (reference)."""
    from v5 import eval58 as ev
    cfg = dict(ev.SPLITS[split] if split == 'dev' else {})
    cfg.update(base=SPLITS[split]['base'], annotations=SPLITS[split]['annotations'], objects=SPLITS[split]['objects'],
               odometry=Path('-'), exclude=None)
    sp = ev.Split('test' if split == 'test' else 'dev', cfg)
    t_out, _ = ev.arm_outputs(sp, 'T', tk.FROZEN)
    _, rt = ev.tracking(sp, t_out, 'T')
    groups = sorted(sp.order)
    rows = []
    for arm, path in arm_files.items():
        sp.odometry = ev.load_odometry(path, sp.order)
        o_out, _ = ev.arm_outputs(sp, 'O', tk.FROZEN)
        counts, ro = ev.tracking(sp, o_out, 'O')
        keys = ev.paired_keys(ro, rt)
        ta, tb = ev.moving_table(ro, ev.TAU['O'], keys), ev.moving_table(rt, ev.TAU['T'], keys)
        point, lo, hi = ev.bootstrap_ba(ta, tb, groups, seed=SEED, draws=DRAWS)
        m = ev.summarize(counts.values())
        rows.append(dict(arm=arm, ba_minus_T=point, lo=lo, hi=hi, records=len(keys), mota=m['mota'], idf1=m['idf1']))
    return rows


def decide(diffs):
    """The three pre-registered decisions (v5/v59.md 6) from the comparison rows."""
    get = {d['comparison']: d for d in diffs}
    d1, d2, d3 = get['D1'], get['D2'], get['D3']
    return {
        'D1': dict(failure_rate_diff=d1['failure_rate_diff'], lo=d1['failure_lo'], hi=d1['failure_hi'],
                   holds=bool(d1['failure_hi'] < 0),
                   conclusion='failure check reduces gross failures' if d1['failure_hi'] < 0 else 'no evidence'),
        'D2': dict(rpe_clipped_diff=d2['rpe_clipped_diff'], lo=d2['rpe_lo'], hi=d2['rpe_hi'], holds=bool(d2['rpe_hi'] < 0),
                   conclusion='removing all vehicles improves registration' if d2['rpe_hi'] < 0 else 'no evidence'),
        'D3': dict(rpe_clipped_diff=d3['rpe_clipped_diff'], lo=d3['rpe_lo'], hi=d3['rpe_hi'], holds=bool(d3['rpe_hi'] < 0),
                   conclusion='removing moving vehicles improves registration' if d3['rpe_hi'] < 0 else 'no evidence')}


def evaluate(split, results=Path('results'), figures=Path('artifacts/v59'), out=None, forecast=True):
    from v5 import odom59
    from v4.associate44b import sha
    order, ego = reference(split)
    out = Path(out or SPLITS[split]['out'])
    files = {a: out / f'odom59_{a}.json' for a in ARMS}
    data = {a: load_arm(p, order) for a, p in files.items()}
    tables = {a: pair_table(order, ego, d) for a, d in data.items()}
    pairs = len(tables['I'])
    check(all(len(t) == pairs for t in tables.values()), 'Arms differ in pairs')
    scene = np.array([r['scene'] for r in tables['I']])
    groups = sorted(order)
    summary = [summary_row(a, tables[a]) for a in ARMS]
    cols = {a: np.column_stack([[r['fail'] for r in tables[a]], [r['clip'] for r in tables[a]]]).astype(float)
            for a in ARMS}
    comps = (('F', 'I', 'D1', 0), ('A', 'F', 'D2', 1), ('M', 'F', 'D3', 1), ('M', 'A', 'M-A', 1),
             ('A', 'I', 'A-I', 1), ('M', 'I', 'M-I', 1))
    diffs = []
    for a, b, name, k in comps:
        both = np.column_stack([cols[a] - cols[b]])
        pt, lo, hi = scene_bootstrap(both, scene, groups)
        diffs.append(dict(comparison=name, a=a, b=b, failure_rate_diff=float(pt[0]), failure_lo=float(lo[0]),
                          failure_hi=float(hi[0]), rpe_clipped_diff=float(pt[1]), rpe_lo=float(lo[1]), rpe_hi=float(hi[1])))
    scenes = {a: scene_table(order, ego, data[a]) for a in ARMS}
    scene_rows = []
    for k, s in enumerate(groups):
        r = dict(scene=s, path_m=scenes['I'][k]['path_m'])
        for a in ARMS:
            check(scenes[a][k]['scene'] == s, 'Scene order differs')
            r.update({f'{a}_endpoint_m': scenes[a][k]['endpoint_m'], f'{a}_ate_m': scenes[a][k]['ate_m'],
                      f'{a}_drift_pct': scenes[a][k]['drift_pct']})
        scene_rows.append(r)
    for row in summary:
        a = row['arm']
        dr = [r[f'{a}_drift_pct'] for r in scene_rows if r[f'{a}_drift_pct'] is not None]
        row['drift_pct_median'] = float(np.median(dr)) if dr else None
        row['drift_scenes'] = len(dr)
        row['ate_m_median'] = float(np.median([r[f'{a}_ate_m'] for r in scene_rows]))
    pair_rows = []
    for k, r0 in enumerate(tables['I']):
        r = dict(scene=r0['scene'], a=r0['a'], b=r0['b'], ref_m=r0['ref_m'])
        for a in ARMS:
            t = tables[a][k]
            r.update({f'{a}_e_t': t['e_t'], f'{a}_e_yaw': t['e_yaw'], f'{a}_fail': t['fail'], f'{a}_support': t['support'],
                      f'{a}_flagged': t['flagged'], f'{a}_kept': t['kept']})
        pair_rows.append(r)
    review = dict(split=split, scenes=len(groups), pairs=pairs, s_star=odom59.S_STAR,
                  constants=dict(FAIL_M=FAIL_M, FAIL_DEG=FAIL_DEG, CLIP=CLIP, MIN_PATH=MIN_PATH, SEED=SEED, DRAWS=DRAWS),
                  scripts={n: sha(Path(__file__).with_name(f'{n}.py')) for n in FROZEN_FILES},
                  inputs={str(p): sha(p) for p in files.values()},
                  summary=summary, comparisons=diffs)
    if forecast:
        review['downstream'] = downstream(split, files)
    if split == 'test':
        review['decisions'] = decide(diffs)
    else:
        review['decisions'] = 'development only, no decision'
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results / f'v59_{split}_summary.csv', summary)
    write_csv(results / f'v59_{split}_comparisons.csv', diffs)
    write_csv(results / f'v59_{split}_scenes.csv', scene_rows)
    write_csv(results / f'v59_{split}_pairs.csv', pair_rows)
    (results / f'v59_{split}_review.json').write_text(json.dumps(review, indent=2, allow_nan=False, default=float)
                                                      + '\n', encoding='utf8', newline='\n')
    try:
        figure(review, tables, figures / f'{split}_odometry.png')
    except Exception as e:  # the results above are already written
        print('figure skipped:', type(e).__name__, e)
    return review


def figure(review, tables, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(I='#9a9a9a', F='#257de0', A='#f47230', M='#00b894')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for a in ARMS:
        e = np.sort([r['e_t'] for r in tables[a]])
        axes[0].plot(np.maximum(e, 1e-4), 1 - np.arange(len(e)) / len(e), color=colors[a], lw=1.5, label=a)
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].axvline(FAIL_M, color='#666666', lw=0.8, ls='--')
    axes[0].set_xlabel('pair translation error (m)')
    axes[0].set_ylabel('share of pairs with a larger error')
    axes[0].legend(frameon=False, fontsize=7)
    rows = [d for d in review['comparisons'] if d['comparison'] in ('D1', 'D2', 'D3')]
    for k, d in enumerate(rows):
        key = ('failure_rate_diff', 'failure_lo', 'failure_hi') if d['comparison'] == 'D1' else \
              ('rpe_clipped_diff', 'rpe_lo', 'rpe_hi')
        pt, lo, hi = (d[x] for x in key)
        axes[1].errorbar([pt], [k], xerr=[[pt - lo], [hi - pt]], fmt='o', color='#191919', capsize=3)
        axes[1].text(hi, k + 0.15, f"{d['comparison']} {d['a']}-{d['b']} {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]", fontsize=7)
    axes[1].axvline(0, color='#f47230', lw=1, ls='--')
    axes[1].set_yticks([])
    axes[1].set_xlabel('D1: failure rate difference; D2, D3: clipped RPE difference (m)')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"{review['split']}: {review['pairs']} keyframe pairs, {review['scenes']} scenes", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=tuple(SPLITS))
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--out', type=Path, help='odometry files elsewhere than artifacts/v59/<split>')
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--no-downstream', action='store_true')
    a = p.parse_args()
    if a.freeze:
        print(json.dumps(write_freeze(), indent=2))
        return
    check(a.split is not None, '--split is required')
    if a.sweep:
        check(a.split == 'dev', 'The threshold sweep is for development only')
        sweep('dev', a.results, a.out)
        return
    if a.split == 'test':
        verify_freeze()
        check(Path('results/v59_dev_review.json').exists(), 'Run the development split first')
    r = evaluate(a.split, a.results, out=a.out, forecast=not a.no_downstream)
    for s in r['summary']:
        print(f"{s['arm']}: failures {s['failures']}/{s['pairs']} ({s['failure_rate']:.4f}) RPEc {s['rpe_clipped']:.4f} "
              f"median {s['e_t_median']:.4f} m, yaw {s['e_yaw_median']:.3f} deg; flagged {s['flagged']} "
              f"(rejected ICP failed {s['flagged_rejected_failures']}); kept {s['kept_mean']:.4f}; "
              f"drift median {s['drift_pct_median']}")
    for d in r['comparisons']:
        print(f"{d['comparison']:4} {d['a']}-{d['b']}: failure rate {d['failure_rate_diff']:+.4f} [{d['failure_lo']:+.4f}, "
              f"{d['failure_hi']:+.4f}]  RPEc {d['rpe_clipped_diff']:+.4f} [{d['rpe_lo']:+.4f}, {d['rpe_hi']:+.4f}]")
    for d in r.get('downstream', []):
        print('downstream', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    print('decisions:', json.dumps(r['decisions']))


if __name__ == '__main__':
    main()
