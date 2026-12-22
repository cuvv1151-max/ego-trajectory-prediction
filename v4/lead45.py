"""V4.5 paired offline test: the nuScenes forecaster's lead-vehicle inputs taken from annotations (arm A),
from perception (arm B) or left out (arm C). Design and decision rules: v4/v45.md.

    python -m v4.lead45 objects --split dev    # perceived vehicles per keyframe: arm H on YOLO car/truck/bus masks
    python -m v4.lead45 evaluate --split dev   # features, forecaster, metrics; dev reports, test decides

The forecaster is the frozen 21-feature residual MLP (src.models.residual_mlp, seeds 17/37/73, unchanged settings),
retrained without any part-08 scene; the original split is reproduced first as a check. Only the seven lead
columns differ between arms. Arm B uses perception at the current keyframe and earlier keyframes only.
"""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from v4 import distance44c as d44
from v4 import distance44c2 as H
from v4.associate44b import WEIGHT, check, masks_for, sha
from v4.frames45 import Calibration, root_of, scenes

LEAD_COLS = (12, 13, 14, 15, 16, 19, 20)
CLASSES = ('car', 'truck', 'bus')  # vehicle.car includes vans and SUVs that YOLO calls truck or bus (v4/v45.md 6)
FORWARD, LATERAL = 40.0, 2.0       # configs/default.yaml forward_m, lateral_m
PRIOR = {c: d44.PRIOR[c] for c in CLASSES}   # V4.4c half-depth priors, metres, along the horizontal LiDAR ray
OBJECTS = 'objects_vehicles.json'  # objects.json of the first development run kept car only
MERGE = 1.0                        # same car seen by two front cameras: centres closer than this
GATE = 3.5                         # association to the previous keyframe, metres (static or co-moving hypothesis)
MATCH = 2.5                        # perceived lead counts as the annotated lead within this distance (description)
SEEDS = (17, 37, 73)
SEED, DRAWS, NONINF = 46, 10000, 0.02
WINDOWS = Path('artifacts/v45/windows.npz')
TRAIN_WINDOWS = 18438              # original training scenes outside part 08


# ---------- perception: one list of cars per keyframe ----------

def car_objects(root, base=Path('artifacts/v41')):
    tasks = json.loads((root / 'v57/pilot/tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())
    check(seg['task'] == 'segment' and seg['sha256'] == WEIGHT and [r['task'] for r in seg['rows']] == tasks,
          'Unexpected segment predictions')
    frames = d44.Frames(base)
    out = {t['token']: [] for t in tasks}
    scans = {}
    for i, t in enumerate(tasks):
        boxes = seg['rows'][i]['boxes']
        if not any(b['category'] in CLASSES for b in boxes):
            continue
        token, cam = t['token'], t['camera']
        if token not in scans:
            with np.load(root / 'v57' / token / 'scan.npz') as f:
                scans = {token: (f['points'], f['world'])}
        points, world = scans[token]
        w, h = seg['rows'][i]['size']
        with np.load(root / 'v57' / token / (cam + '.npz')) as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        masks = masks_for(root / 'v44a/segment' / f'{i:03}.npz', len(boxes), h, w)
        K, c2e = H.camera(frames, token, cam)
        for j, b in enumerate(boxes):
            if b['category'] not in CLASSES:
                continue
            s, _ = H.arm_h(uv, z, b['xyxy'], masks[j], 1, K, c2e)
            if not s.any():
                continue
            p = points[ids[s]] @ world[:3, :3].T + world[:3, 3]
            surface = np.median(p[:, :2], axis=0)
            ray = surface - world[:2, 3]
            centre = surface + PRIOR[b['category']] * ray / max(np.linalg.norm(ray), 1e-6)
            out[token].append(dict(category=b['category'], camera=cam, instance=j, n=int(s.sum()),
                                   score=round(b['score'], 4),
                                   xy=[float(centre[0]), float(centre[1])],
                                   surface=[float(surface[0]), float(surface[1])]))
    return {k: merge(v) for k, v in out.items()}


def merge(objs):
    """One entry per car: across cameras, centres closer than MERGE are the same car; keep the most points."""
    keep = []
    for o in sorted(objs, key=lambda o: (-o['n'], o['camera'], o['instance'])):
        if all(math.dist(o['xy'], k['xy']) >= MERGE for k in keep):
            keep.append(o)
    return keep


# ---------- features: the same formulas as src.features.motion ----------

def yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ego_track(cal, samples):
    """Keyframe ego pose (xy, heading) and time, from the LIDAR_TOP sample_data ego pose, as src.datasets.nuscenes."""
    out = {}
    for s in samples:
        r = cal.rows(s['sample_token'])['LIDAR_TOP']
        p = cal.poses[r['ego_pose_token']]
        out[s['sample_token']] = (np.array(p['translation'][:2], float), yaw(p['rotation']), r['timestamp'] / 1e6)
    return out


def associate(q, ego_k, ego_prev, candidates, gate=GATE):
    """Previous-keyframe match for a car at world position q: the nearest candidate under the smaller of the
    static distance and the co-moving distance (q shifted by the ego displacement); None beyond the gate."""
    best, pick = gate, None
    for o in candidates:
        o = np.asarray(o, float)
        d = min(np.linalg.norm(o - q), np.linalg.norm(o - (q - (ego_k - ego_prev))))
        if d < best:
            best, pick = d, o
    return pick


def lead_features(history, ego, objects, dt3):
    """The seven lead columns for one window. history: five sample tokens, oldest first, current last.
    objects: token -> list of world xy. Only confirmed cars are candidates: a car counts if it associates with a
    car of the previous keyframe (v4/v45.md 6.2), so a lead always comes with a relative speed, as in training.
    Returns (cols dict, lead world xy or None)."""
    t = history[-1]
    xy, a, time = ego[t]
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    cands = []
    for o in objects.get(t, []):
        x, y = (np.asarray(o, float) - xy) @ rot
        if 0 < x < FORWARD and abs(y) < LATERAL:
            cands.append((x, y, tuple(o)))
    cols = dict.fromkeys(LEAD_COLS, 0.0)
    chain = None
    for px, py, key in sorted(cands):
        prev = associate(np.asarray(key, float), xy, ego[history[-2]][0], objects.get(history[-2], []))
        if prev is not None:
            chain = [np.asarray(key, float), prev]
            break
    if chain is None:
        return cols, None
    cols[12], cols[13], cols[14] = 1.0, px, py
    for k in range(len(history) - 2, 0, -1):
        m = associate(chain[-1], ego[history[k]][0], ego[history[k - 1]][0], objects.get(history[k - 1], []))
        if m is None:
            break
        chain.append(m)
    rel = ((chain[0] - chain[1]) - (xy - ego[history[-2]][0])) @ rot / dt3
    cols[15], cols[16] = 1.0, float(rel[0])
    if len(chain) >= 3:
        times = np.array([ego[history[-1 - j]][2] - time for j in range(len(chain))])
        vx, vy = np.polyfit(times, np.array(chain), 1)[0]
        cols[19], cols[20] = 1.0, float(np.array([vx, vy]) @ [math.cos(a), math.sin(a)])
    return cols, key


# ---------- forecaster ----------

def train(X, B, Y, mask):
    import tempfile, os
    from src.models.residual_mlp import train_residual
    models = {}
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.npz'
            train_residual(X, B, seed, mask, Y, path)
            with np.load(path) as f:
                models[seed] = dict(f)
    return models


def predict(p, X, B):
    x = (X - p['mean']) / np.maximum(p['std'], 0.01)
    return B + ((np.tanh(x @ p['w'] + p['b']) @ p['u'] + p['c']) * p['scale']).reshape(-1, 6, 2)


def reproduce(z):
    """Retrain on the original split and compare validation ADE with results/ablation_results.csv."""
    ref = {int(r['seed']): float(r['ADE_m']) for r in csv.DictReader(Path('results/ablation_results.csv')
           .open(encoding='utf-8-sig')) if r['model'] == 'motion' and r['slice'] == 'all'}
    models = train(z['X'], z['B'], z['Y'], ~z['val'])
    got = {s: float(np.linalg.norm(predict(m, z['X'], z['B'])[z['val']] - z['Y'][z['val']], axis=2).mean())
           for s, m in models.items()}
    check(all(abs(got[s] - ref[s]) < 1e-8 for s in SEEDS), f'Frozen forecaster not reproduced: {got} vs {ref}')
    return got


# ---------- evaluation ----------

def scene_bootstrap(values, scene, groups, seed=SEED, draws=DRAWS):
    """Window-weighted mean of each column with a scene-resampling 95% interval."""
    idx = [np.flatnonzero(scene == g) for g in groups]
    sums = np.array([values[i].sum(0) for i in idx])
    counts = np.array([len(i) for i in idx], float)
    point = sums.sum(0) / counts.sum()
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    boot = sums[pick].sum(1) / np.maximum(counts[pick].sum(1), 1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi


def evaluate(split, base=Path('artifacts/v41'), results=Path('results')):
    root = root_of(split)
    z = dict(np.load(WINDOWS))
    samples = scenes(split)
    part08 = {json.loads(l)['scene'] for l in (base / 'manifest.jsonl').read_text(encoding='utf8').splitlines() if l}
    in08 = np.isin(z['names'], sorted(part08))
    train_mask = ~z['val'] & ~in08
    check(train_mask.sum() == TRAIN_WINDOWS, f'{train_mask.sum()} training windows, expected {TRAIN_WINDOWS}')
    reproduced = reproduce(z)
    models = train(z['X'], z['B'], z['Y'], train_mask)
    want = {s['scene'] for s in samples}
    sel = np.flatnonzero(np.isin(z['names'], sorted(want)))
    objects = json.loads((root / OBJECTS).read_bytes())
    objs = {t: [o['xy'] for o in v] for t, v in objects.items()}
    cal = Calibration(base)
    ego = ego_track(cal, samples)
    order = {}
    for s in samples:
        order.setdefault(s['scene'], []).append(s['sample_token'])
    position = {t: (sc, k) for sc, toks in order.items() for k, t in enumerate(toks)}
    X, Y, Bse = z['X'][sel], z['Y'][sel], z['B'][sel]
    XB, XC = X.copy(), X.copy()
    XC[:, list(LEAD_COLS)] = 0.0
    leads = []
    for n, i in enumerate(sel):
        sc, k = position[z['T'][i]]
        check(k >= 4, 'Window without four earlier keyframes')
        history = order[sc][k - 4:k + 1]
        check(np.isclose(ego[history[-1]][2] - ego[history[-2]][2], X[n, 11], atol=1e-6), 'Time base differs')
        cols, key = lead_features(history, ego, objs, X[n, 11])
        for c, v in cols.items():
            XB[n, c] = v
        leads.append(key)
    preds = {arm: np.stack([predict(models[s], Xa, Bse) for s in SEEDS]) for arm, Xa in
             (('A', X), ('B', XB), ('C', XC))}
    err = {arm: np.linalg.norm(p - Y[None], axis=3).mean(2).mean(0) for arm, p in preds.items()}
    fde = {arm: np.linalg.norm(p[:, :, -1] - Y[None, :, -1], axis=2).mean(0) for arm, p in preds.items()}
    dev = {arm: np.linalg.norm(preds[arm] - preds['A'], axis=3).mean(2).mean(0) for arm in ('B', 'C')}
    gt_lead = X[:, 12] > 0
    b_lead = XB[:, 12] > 0
    gt_xy = X[:, 13:15]
    dist = np.where(gt_lead & b_lead, np.hypot(*(XB[:, 13:15] - gt_xy).T), np.nan)
    matched = gt_lead & b_lead & (dist < MATCH)
    speed = np.linalg.norm(X[:, 6:8], axis=1) / X[:, 11]
    scene = z['names'][sel]
    groups = sorted(set(scene))
    rows = []
    for n, i in enumerate(sel):
        rows.append(dict(scene=scene[n], log=z['logs'][i], token=z['T'][i], ego_speed=speed[n],
                         gt_lead=bool(gt_lead[n]), gt_dec=bool(z['dec'][i]), gt_px=X[n, 13], gt_py=X[n, 14],
                         gt_vrel=X[n, 16], gt_speed=X[n, 20], b_lead=bool(b_lead[n]), b_px=XB[n, 13], b_py=XB[n, 14],
                         b_vflag=bool(XB[n, 15]), b_vrel=XB[n, 16], b_sflag=bool(XB[n, 19]), b_speed=XB[n, 20],
                         lead_distance=None if np.isnan(dist[n]) else dist[n], matched=bool(matched[n]),
                         ade_A=err['A'][n], ade_B=err['B'][n], ade_C=err['C'][n], fde_A=fde['A'][n],
                         fde_B=fde['B'][n], fde_C=fde['C'][n], dev_B=dev['B'][n], dev_C=dev['C'][n]))
    strata = dict(all=np.ones(len(sel), bool), gt_lead=gt_lead, gt_no_lead=~gt_lead, gt_dec=z['dec'][sel],
                  ego_below_0_5=speed < 0.5, ego_at_least_0_5=speed >= 0.5)
    summary = []
    for name, m in strata.items():
        if not m.any():
            continue
        cols = np.column_stack([err['A'], err['B'], err['C'], fde['A'], fde['B'], fde['C'], dev['B'], dev['C'],
                                err['B'] - err['C'], err['A'] - err['C'], dev['B'] - dev['C']])[m]
        pt, lo, hi = scene_bootstrap(cols, scene[m], sorted(set(scene[m])))
        names = ('ade_A', 'ade_B', 'ade_C', 'fde_A', 'fde_B', 'fde_C', 'dev_B', 'dev_C', 'ade_B_minus_C',
                 'ade_A_minus_C', 'dev_B_minus_C')
        summary.append(dict(stratum=name, windows=int(m.sum()), scenes=len(set(scene[m])),
                            **{k: float(v) for k, v in zip(names, pt)},
                            **{k + '_lo': float(v) for k, v in zip(names, lo)},
                            **{k + '_hi': float(v) for k, v in zip(names, hi)}))
    quality = dict(windows=len(sel), gt_lead=int(gt_lead.sum()), b_lead=int(b_lead.sum()),
                   matched=int(matched.sum()), missed=int((gt_lead & ~b_lead).sum()),
                   wrong=int((gt_lead & b_lead & ~matched).sum()), false_lead=int((~gt_lead & b_lead).sum()),
                   lead_distance_median=float(np.nanmedian(dist)) if np.isfinite(dist).any() else None,
                   px_error_median_matched=float(np.median((XB[matched, 13] - gt_xy[matched, 0]))) if matched.any()
                   else None,
                   vrel_error_median_abs=float(np.median(np.abs(XB[matched & (XB[:, 15] > 0), 16]
                                                                 - X[matched & (XB[:, 15] > 0), 16])))
                   if (matched & (XB[:, 15] > 0)).any() else None)
    allrow = summary[0]
    decision = None
    if split == 'test':
        closer = allrow['dev_B_minus_C_hi'] < 0
        harmless = allrow['ade_B_minus_C_hi'] < NONINF
        decision = {'perception lead (B) minus no lead (C)': 'B useful: plans closer to the annotated-lead plans, '
                    'error not worse' if closer and harmless else 'no evidence',
                    'components': dict(deviation_upper_below_0=bool(closer), ade_upper_below_0_02m=bool(harmless))}
    review = dict(split=split, scenes=len(groups), windows=len(sel), objects_sha256=sha(root / OBJECTS),
                  windows_sha256=sha(WINDOWS), script=sha(Path(__file__)), reproduced_frozen_val_ade=reproduced,
                  constants=dict(CLASSES=CLASSES, FORWARD=FORWARD, LATERAL=LATERAL, PRIOR=PRIOR, MERGE=MERGE,
                                 GATE=GATE, MATCH=MATCH, NONINF=NONINF, SEED=SEED, DRAWS=DRAWS),
                  quality=quality, summary=summary,
                  decisions=decision if decision else 'development only, no decision')
    d44.write(results / f'v45_{split}_windows.csv', rows)
    d44.write(results / f'v45_{split}_summary.csv', summary)
    (results / f'v45_{split}_review.json').write_text(json.dumps(review, indent=2, allow_nan=False) + '\n',
                                                     encoding='utf8', newline='\n')
    figure(rows, Path('artifacts/v45') / f'{split}_lead.png')
    return review


def figure(rows, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    both = [r for r in rows if r['gt_lead'] and r['b_lead']]
    axes[0].scatter([r['gt_px'] for r in both], [r['b_px'] for r in both], s=10,
                    c=['#2a6fdb' if r['matched'] else '#d1495b' for r in both])
    axes[0].plot([0, 40], [0, 40], color='#888', lw=.8)
    axes[0].set_xlabel('annotated lead, forward offset (m)')
    axes[0].set_ylabel('perceived lead, forward offset (m)')
    gl = sum(r['gt_lead'] for r in rows)
    axes[0].set_title(f'{len(both)} of {gl} annotated leads have a perceived lead (blue: within {MATCH} m)',
                      fontsize=9)
    d = np.array([r['dev_B'] - r['dev_C'] for r in rows if r['gt_lead']])
    e = np.array([r['dev_B'] - r['dev_C'] for r in rows if not r['gt_lead']])
    bins = np.linspace(-1, 1, 41)
    axes[1].hist(np.clip(d, -1, 1), bins=bins, alpha=.6, color='#2a6fdb', label=f'annotated lead ({len(d)})')
    axes[1].hist(np.clip(e, -1, 1), bins=bins, alpha=.6, color='#e0a030', label=f'no annotated lead ({len(e)})')
    axes[1].set_xlabel('deviation from the annotated-lead plan: B minus C (m, clipped)')
    axes[1].set_ylabel('windows')
    axes[1].set_yscale('log')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('objects', 'evaluate'))
    p.add_argument('--split', choices=('dev', 'test'), required=True)
    a = p.parse_args()
    root = root_of(a.split)
    if a.step == 'objects':
        out = root / OBJECTS
        check(not out.exists(), f'{out} exists; not overwritten')
        objs = car_objects(root)
        out.write_text(json.dumps(objs), encoding='utf8', newline='\n')
        print(len(objs), 'keyframes,', sum(map(len, objs.values())), 'perceived cars', flush=True)
        return
    if a.split == 'test':
        check(Path('results/v45_dev_review.json').exists(), 'Run the development split first')
    r = evaluate(a.split)
    q = r['quality']
    print(f"{r['split']}: {r['scenes']} scenes, {r['windows']} windows; annotated leads {q['gt_lead']}, perceived "
          f"{q['b_lead']}, matched {q['matched']}, missed {q['missed']}, wrong {q['wrong']}, false {q['false_lead']}")
    for s in r['summary']:
        print(f"{s['stratum']:17} n {s['windows']:5}  ADE A {s['ade_A']:.4f} B {s['ade_B']:.4f} C {s['ade_C']:.4f}"
              f"  B-C {s['ade_B_minus_C']:+.4f} [{s['ade_B_minus_C_lo']:+.4f}, {s['ade_B_minus_C_hi']:+.4f}]"
              f"  dev B {s['dev_B']:.4f} C {s['dev_C']:.4f}  B-C {s['dev_B_minus_C']:+.4f} "
              f"[{s['dev_B_minus_C_lo']:+.4f}, {s['dev_B_minus_C_hi']:+.4f}]")
    print('decisions:', r['decisions'])


if __name__ == '__main__':
    main()
