"""V5.8 evaluation: tracking metrics against the annotations, moving/static classification and the forecaster's
lead inputs, for the arms D, B, T, O and N of v5/v58.md.

    python -m v5.eval58 --split dev     # part 08 (85 scenes): reports only
    python -m v5.eval58 --split test    # part 09 test block: reports and the three pre-registered decisions

Annotations and reference poses are used here only to score and to put every arm's output in one frame.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from v5 import track58 as tk

VALID = ('vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid', 'vehicle.bus.bendy')
X_MIN, R_MAX, R_IGNORE = 2.0, 40.0, 42.0
MATCH = 2.0          # tracking match radius, m (nuScenes tracking)
LEAD_MATCH = 2.5     # perceived lead within this of the annotated lead (v4/lead45.py MATCH)
MOVING = 1.0         # annotated speed at or above this is moving, m/s
MAX_GAP = 1.5        # annotation velocity: neighbours at most this far apart, s (nuScenes box_velocity)
TAUS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
SEED, DRAWS = 58, 10000
MARGIN_D2, NONINF = 0.03, 0.02
ARMS = ('D', 'B', 'T', 'O', 'N')
SPLITS = {
    'dev': dict(base=Path('artifacts/v41'), annotations=Path('artifacts/v45/part08_annotations.json'),
                objects=[Path('artifacts/v45/dev/objects_vehicles.json'),
                         Path('artifacts/v45/test/objects_vehicles.json')],
                odometry=Path('artifacts/v58/dev/ego58.json'), exclude='part08'),
    'test': dict(base=Path('artifacts/v58/base'), annotations=Path('artifacts/v58/base/annotations.json'),
                 objects=[Path('artifacts/v58/test/objects_vehicles.json')],
                 odometry=Path('artifacts/v58/test/ego58.json'), exclude='part09'),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


# ---------- data ----------

def manifest_rows(base, scenes=None):
    rows = [json.loads(l) for l in (base / 'manifest.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    if scenes is not None:
        rows = [r for r in rows if r['scene'] in scenes]
    return sorted(rows, key=lambda r: (r['scene'], r['lidar_us']))


def test_scenes(base=Path('artifacts/v58/base')):
    sel = json.loads((base / 'selection.json').read_bytes())
    return set(sel['test_scenes'])


class Split:
    """Everything one split needs: keyframe order per scene, reference ego poses, perceived objects, annotations."""

    def __init__(self, name, cfg=None):
        from v4.frames45 import Calibration
        from v4.lead45 import ego_track
        cfg = cfg or SPLITS[name]
        self.name, self.cfg = name, cfg
        base = cfg['base']
        samples = manifest_rows(base, test_scenes(base) if name == 'test' else None)
        self.samples = samples
        self.order = {}
        for s in samples:
            self.order.setdefault(s['scene'], []).append(s['sample_token'])
        self.ego = ego_track(Calibration(base), samples)
        objs = {}
        for path in cfg['objects']:
            objs.update(json.loads(Path(path).read_bytes()))
        check(set(objs) >= {s['sample_token'] for s in samples}, 'Perceived objects missing for some keyframes')
        self.objects = {t: [o['xy'] for o in objs[t]] for t in self.ego}
        ann = json.loads(Path(cfg['annotations']).read_bytes())
        self.ann = {t: ann[t]['annotations'] for t in self.ego}
        self.gt_velocity = annotation_velocity(self.order, self.ego, self.ann)
        self.odometry = None
        if Path(cfg['odometry']).exists():
            self.odometry = load_odometry(cfg['odometry'], self.order)


def annotation_velocity(order, ego, ann):
    """(token, instance) -> world xy velocity by central difference of neighbouring keyframes (one-sided at the
    ends), neighbours at most MAX_GAP apart; NaN when the instance has no usable neighbour."""
    out = {}
    for toks in order.values():
        seen = {}
        for t in toks:
            for a in ann[t]:
                seen.setdefault(a['instance'], []).append((ego[t][2], t, np.asarray(a['translation'][:2], float)))
        for inst, rows in seen.items():
            for k, (time, t, p) in enumerate(rows):
                lo = rows[k - 1] if k > 0 and time - rows[k - 1][0] <= MAX_GAP else None
                hi = rows[k + 1] if k + 1 < len(rows) and rows[k + 1][0] - time <= MAX_GAP else None
                a, b = (lo or (time, t, p)), (hi or (time, t, p))
                out[(t, inst)] = (b[2] - a[2]) / (b[0] - a[0]) if b[0] > a[0] else np.full(2, np.nan)
    return out


def load_odometry(path, order):
    """token -> 2D ICP pose (xy, yaw) in the frame of the scene's first keyframe, plus failure counts."""
    data = json.loads(Path(path).read_bytes())
    poses = {}
    for scene, toks in order.items():
        d = data['scenes'][scene]
        check(d['tokens'] == toks, f'Odometry keyframes differ for {scene}')
        for t, p in zip(toks, tk.compose(d['relative'])):
            poses[t] = p
    return poses


# ---------- arms: outputs and histories in the world frame ----------

def arm_outputs(split, arm, params):
    """{token: [dict(id, xy world, v_vehicle or None)]} and {id: {token: (filtered, raw)}} in world, per scene."""
    outs, hists = {}, {}
    for scene, toks in split.order.items():
        ego = split.ego
        if arm == 'D':
            o = {t: [dict(id=f'{t}:{j}', xy=np.asarray(p, float), v=None, raw=np.asarray(p, float), hit=True)
                     for j, p in enumerate(split.objects[t])] for t in toks}
            h = {}
        elif arm in ('B', 'T'):
            frames = tk.world_frames(toks, ego, split.objects)
            o, h = tk.chain_b(frames) if arm == 'B' else tk.run_tracker(frames, params)
            for t in toks:
                for r in o[t]:
                    r['v'] = r['v'] @ tk.rot2(ego[t][1])
        elif arm == 'O':
            check(split.odometry is not None, 'Odometry poses missing: run python -m v5.ego58 first')
            odo = split.odometry
            o, h = tk.run_tracker(tk.odometry_frames(toks, ego, split.objects, odo), params)
            back = lambda xy, t: tk.from_vehicle(tk.to_vehicle(xy, odo[t]), ego[t])[0]
            for t in toks:
                for r in o[t]:
                    r['xy'], r['raw'] = back(r['xy'], t), back(r['raw'], t)
                    r['v'] = r['v'] @ tk.rot2(odo[t][1])
            h = {i: {t: (back(a, t), back(b, t)) for t, (a, b) in hh.items()} for i, hh in h.items()}
        elif arm == 'N':
            o, h = tk.run_tracker(tk.vehicle_frames(toks, ego, split.objects), params)
            back = lambda xy, t: tk.from_vehicle(xy, ego[t])[0]
            for t in toks:
                for r in o[t]:
                    r['xy'], r['raw'], r['v'] = back(r['xy'], t), back(r['raw'], t), None
            h = {i: {t: (back(a, t), back(b, t)) for t, (a, b) in hh.items()} for i, hh in h.items()}
        else:
            raise ValueError(arm)
        for t in toks:
            for r in o[t]:
                r['id'] = f'{scene}:{r["id"]}'
        outs.update(o)
        hists.update({f'{scene}:{i}': v for i, v in h.items()})
    return outs, hists


# ---------- tracking metrics ----------

def gt_sets(split, t):
    """Valid and ignored annotations at keyframe t: lists of (instance, world xy)."""
    xy, a = split.ego[t][0], split.ego[t][1]
    valid, ignore = [], []
    for g in split.ann[t]:
        if not g['category'].startswith('vehicle.'):
            continue
        p = np.asarray(g['translation'][:2], float)
        x, y = (p - xy) @ tk.rot2(a)
        r = math.hypot(x, y)
        ok = g['category'] in VALID and g['count'] >= 1 and x >= X_MIN and r <= R_MAX
        if ok:
            valid.append((g['instance'], p))
        elif x >= 0 and r <= R_IGNORE:
            ignore.append((g['instance'], p))
    return valid, ignore


BINS = ('near', 'far')   # annotation (or prediction) range at most 20 m, or 20-40 m


def range_bin(p, pose):
    return 'near' if np.linalg.norm(np.asarray(p, float) - pose[0]) <= 20.0 else 'far'


def in_region(p, pose):
    x, y = (np.asarray(p, float) - pose[0]) @ tk.rot2(pose[1])
    return x >= X_MIN and math.hypot(x, y) <= R_MAX


def match_frame(preds, valid, ignore):
    """Hungarian on centre distance (<= MATCH) between predictions and valid annotations, then leftover
    predictions against ignored ones. Returns (pairs [(pred index, valid index, distance)], fp indices)."""
    pairs = []
    if preds and valid:
        D = np.linalg.norm(np.array([p['xy'] for p in preds])[:, None] - np.array([g[1] for g in valid])[None], axis=2)
        r, c = linear_sum_assignment(np.where(D <= MATCH, D, 1e6))
        pairs = [(i, j, float(D[i, j])) for i, j in zip(r, c) if D[i, j] <= MATCH]
    used = {i for i, _, _ in pairs}
    fp = []
    for i, p in enumerate(preds):
        if i in used:
            continue
        if ignore and min(np.linalg.norm(p['xy'] - g[1]) for g in ignore) <= MATCH:
            continue
        fp.append(i)
    return pairs, fp


def tracking(split, outs, arm):
    """Per-scene CLEAR MOT and IDF1 counts, plus per-match records for velocity and moving/static."""
    scenes, records = {}, {}
    for scene, toks in split.order.items():
        c = dict(gt=0, tp=0, fp=0, fn=0, ids=0, dist=0.0, pred=0)
        for b in BINS:
            c.update({f'{k}_{b}': 0 for k in ('gt', 'tp', 'fp')})
        last, pair_frames, gt_frames, pred_frames = {}, {}, 0, 0
        for t in toks:
            pose = split.ego[t]
            preds = [p for p in outs[t] if in_region(p['xy'], pose)]
            valid, ignore = gt_sets(split, t)
            pairs, fp = match_frame(preds, valid, ignore)
            considered = len(pairs) + len(fp)
            c['gt'] += len(valid)
            c['tp'] += len(pairs)
            c['fp'] += len(fp)
            c['fn'] += len(valid) - len(pairs)
            c['pred'] += considered
            for g in valid:
                c['gt_' + range_bin(g[1], pose)] += 1
            for i, j, _ in pairs:
                c['tp_' + range_bin(valid[j][1], pose)] += 1
            for i in fp:
                c['fp_' + range_bin(preds[i]['xy'], pose)] += 1
            gt_frames += len(valid)
            pred_frames += considered
            for i, j, d in pairs:
                inst, pid = valid[j][0], preds[i]['id']
                c['dist'] += d
                if inst in last and last[inst] != pid:
                    c['ids'] += 1
                last[inst] = pid
                pair_frames[(inst, pid)] = pair_frames.get((inst, pid), 0) + 1
                gv = split.gt_velocity.get((t, inst), np.full(2, np.nan))
                v = preds[i]['v']
                gx, gy = (valid[j][1] - pose[0]) @ tk.rot2(pose[1])
                records[(t, inst)] = dict(scene=scene, gt_v=gv @ tk.rot2(pose[1]),
                                          v=None if v is None else np.asarray(v, float), range=math.hypot(gx, gy))
        # IDF1: one-to-one matching of annotation and predicted tracks maximising co-matched frames
        if pair_frames:
            gi = sorted({k[0] for k in pair_frames})
            pi = sorted({k[1] for k in pair_frames})
            M = np.zeros((len(gi), len(pi)))
            for (g, p), n in pair_frames.items():
                M[gi.index(g), pi.index(p)] = n
            r, cc = linear_sum_assignment(-M)
            idtp = float(M[r, cc].sum())
        else:
            idtp = 0.0
        c.update(idtp=idtp, idfn=gt_frames - idtp, idfp=pred_frames - idtp)
        scenes[scene] = c
    return scenes, records


def summarize(counts):
    s = {k: sum(c[k] for c in counts) for k in ('gt', 'tp', 'fp', 'fn', 'ids', 'dist', 'idtp', 'idfn', 'idfp')}
    return dict(recall=s['tp'] / max(s['gt'], 1), precision=s['tp'] / max(s['tp'] + s['fp'], 1),
                mota=1 - (s['fn'] + s['fp'] + s['ids']) / max(s['gt'], 1),
                idf1=2 * s['idtp'] / max(2 * s['idtp'] + s['idfp'] + s['idfn'], 1),
                motp=s['dist'] / max(s['tp'], 1), **{k: s[k] for k in ('gt', 'tp', 'fp', 'fn', 'ids')})


# ---------- moving / static ----------

def moving_table(records, tau, keys=None):
    """Counts (moving right, moving n, static right, static n) per scene over records with both velocities."""
    out = {}
    for k, r in records.items():
        if keys is not None and k not in keys:
            continue
        if r['v'] is None or not np.isfinite(r['gt_v']).all():
            continue
        gm = np.linalg.norm(r['gt_v']) >= MOVING
        pm = np.linalg.norm(r['v']) >= tau
        c = out.setdefault(r['scene'], np.zeros(4))
        c += [gm and pm, gm, (not gm) and (not pm), not gm]
    return out


def balanced(c):
    return 0.5 * (c[0] / max(c[1], 1) + c[2] / max(c[3], 1))


def best_tau(records):
    scores = {tau: balanced(sum(moving_table(records, tau).values(), np.zeros(4))) for tau in TAUS}
    return max(TAUS, key=lambda t: (round(scores[t], 9), -t)), scores


def paired_keys(ra, rb):
    ok = lambda r: r['v'] is not None and np.isfinite(r['gt_v']).all()
    return {k for k in ra.keys() & rb.keys() if ok(ra[k]) and ok(rb[k])}


def bootstrap_ba(ta, tb, groups, seed=SEED, draws=DRAWS):
    """Balanced accuracy difference (a - b) with a scene-resampling 95% interval, from pooled counts."""
    A = np.array([ta.get(g, np.zeros(4)) for g in groups])
    Bm = np.array([tb.get(g, np.zeros(4)) for g in groups])
    def ba(C):
        return 0.5 * (C[..., 0] / np.maximum(C[..., 1], 1) + C[..., 2] / np.maximum(C[..., 3], 1))
    point = ba(A.sum(0)) - ba(Bm.sum(0))
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    diff = ba(A[pick].sum(1)) - ba(Bm[pick].sum(1))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def bootstrap_counts(counts, groups, seed=SEED, draws=DRAWS):
    """MOTA and IDF1 with scene-resampling 95% intervals (descriptive)."""
    keys = ('gt', 'fp', 'fn', 'ids', 'idtp', 'idfp', 'idfn')
    C = np.array([[counts[g][k] for k in keys] for g in groups], float)
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    S = C[pick].sum(1)
    mota = 1 - (S[:, 2] + S[:, 1] + S[:, 3]) / np.maximum(S[:, 0], 1)
    idf1 = 2 * S[:, 4] / np.maximum(2 * S[:, 4] + S[:, 5] + S[:, 6], 1)
    return dict(mota_lo=float(np.percentile(mota, 2.5)), mota_hi=float(np.percentile(mota, 97.5)),
                idf1_lo=float(np.percentile(idf1, 2.5)), idf1_hi=float(np.percentile(idf1, 97.5)))


# ---------- leads and the forecaster ----------

def windows_for(split, z):
    """Indices of the windows of the split's scenes and their five-keyframe histories."""
    want = set(split.order)
    sel = np.flatnonzero(np.isin(z['names'], sorted(want)))
    position = {t: (sc, k) for sc, toks in split.order.items() for k, t in enumerate(toks)}
    hist = []
    for i in sel:
        sc, k = position[z['T'][i]]
        check(k >= 4, 'Window without four earlier keyframes')
        hist.append(split.order[sc][k - 4:k + 1])
    return sel, hist


def lead_columns(split, z, sel, hist, arm, outs=None, hists=None, raw=False):
    """X columns of the windows with arm B (frozen V4.5) or a tracker arm's leads."""
    from v4 import lead45
    X = z['X'][sel].copy()
    pos = None if arm == 'B' else tk.positions(hists, raw)
    for n, h in enumerate(hist):
        dt3 = X[n, 11]
        check(np.isclose(split.ego[h[-1]][2] - split.ego[h[-2]][2], dt3, atol=1e-6), 'Time base differs')
        if arm == 'B':
            cols, _ = lead45.lead_features(h, split.ego, split.objects, dt3)
        else:
            cols, _ = tk.lead_features(h, split.ego, outs, pos, dt3)
        for c, v in cols.items():
            X[n, c] = v
    return X


def lead_quality(X, XA):
    """V4.5 lead counts: matched within LEAD_MATCH, missed, wrong, false; precision, recall, F1."""
    gt, pr = XA[:, 12] > 0, X[:, 12] > 0
    d = np.where(gt & pr, np.hypot(*(X[:, 13:15] - XA[:, 13:15]).T), np.nan)
    matched = gt & pr & (d < LEAD_MATCH)
    m, p, g = int(matched.sum()), int(pr.sum()), int(gt.sum())
    prec, rec = m / max(p, 1), m / max(g, 1)
    vr = matched & (X[:, 15] > 0) & (XA[:, 15] > 0)
    return dict(gt_lead=g, perceived=p, matched=m, missed=int((gt & ~pr).sum()), wrong=int((gt & pr & ~matched).sum()),
                false_lead=int((~gt & pr).sum()), precision=prec, recall=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-12),
                vrel_error_median_abs=float(np.median(np.abs(X[vr, 16] - XA[vr, 16]))) if vr.any() else None,
                with_vrel=int((pr & (X[:, 15] > 0)).sum())), matched


def train_mask(z, split):
    """Original training windows outside the evaluated part (part 08 for dev, all of part 09 for test)."""
    if split.name == 'dev':
        scenes = {json.loads(l)['scene'] for l in (split.cfg['base'] / 'manifest.jsonl').read_text(
            encoding='utf8').splitlines() if l.strip()}
    else:
        scenes = set(json.loads((split.cfg['base'] / 'selection.json').read_bytes())['part09_scenes'])
    return ~z['val'] & ~np.isin(z['names'], sorted(scenes))


# ---------- odometry diagnostics (reference used only to score) ----------

def odometry_errors(split):
    """Per consecutive keyframe pair: translation and heading difference of the ICP motion from the reference
    motion, both expressed in the earlier vehicle frame."""
    if split.odometry is None:
        return None
    dtr, dyaw = [], []
    for toks in split.order.values():
        for a, b in zip(toks, toks[1:]):
            ref = tk.to_vehicle(split.ego[b][0], split.ego[a])[0]
            odo = tk.to_vehicle(split.odometry[b][0], split.odometry[a])[0]
            dtr.append(float(np.linalg.norm(ref - odo)))
            ry = split.ego[b][1] - split.ego[a][1]
            oy = split.odometry[b][1] - split.odometry[a][1]
            dyaw.append(abs(math.degrees(math.atan2(math.sin(ry - oy), math.cos(ry - oy)))))
    q = lambda v: [float(x) for x in np.percentile(v, [50, 95, 100])]
    return dict(pairs=len(dtr), translation_m_p50_p95_max=q(dtr), heading_deg_p50_p95_max=q(dyaw))


# ---------- the whole evaluation ----------

# Per-arm moving thresholds selected on part 08 (v5/v58.md 8): B and T in results/v58_dev_review.json, O in the
# odometry run of the development split. Frozen before any part-09 frame.
TAU = dict(B=2.0, T=1.5, O=1.5)


FREEZE = Path('results/v58_freeze.json')
FROZEN_FILES = ('track58', 'eval58', 'ego58', 'frames58', 'prepare58', 'plot58')


def text_sha(path):
    """SHA-256 of a text file with CRLF read as LF, so a Windows checkout (core.autocrlf) hashes the same."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def freeze_hashes():
    here = Path(__file__).parent
    return {n: text_sha(here / f'{n}.py') for n in FROZEN_FILES}


def verify_freeze(path=FREEZE):
    """Refuse to touch the test block unless the V5.8 scripts are exactly the frozen ones."""
    check(Path(path).exists(), f'{path} missing: the V5.8 parameters are not frozen')
    want = json.loads(Path(path).read_bytes())['scripts']
    got = freeze_hashes()
    bad = [n for n in FROZEN_FILES if want.get(n) != got[n]]
    check(not bad, 'Changed after the freeze: ' + ', '.join(f'v5/{n}.py' for n in bad))
    return got


def write_freeze(path=FREEZE):
    dev = Path('results/v58_dev_review.json')
    check(dev.exists(), 'Run the development split first')
    data = dict(scripts=freeze_hashes(), params=tk.FROZEN.as_dict(), tau=TAU, dev_review=text_sha(dev),
                note='v5/v58.md 8: frozen on part 08 before any part-09 frame was read')
    Path(path).write_text(json.dumps(data, indent=2) + '\n', encoding='utf8', newline='\n')
    return data


def night_scenes(base):
    rows = json.loads((base / 'meta/scene.json').read_bytes())
    return {r['name'] for r in rows if 'night' in r['description'].lower()}


def write_csv(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0]) if rows else []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def evaluate(split_name, arms=ARMS, forecast=True, tag='', results=Path('results'), figures=Path('artifacts/v58'),
             odometry=None):
    from v4.associate44b import sha
    cfg = dict(SPLITS[split_name])
    if odometry:
        cfg['odometry'] = Path(odometry)
    sp = Split(split_name, cfg)
    params = tk.FROZEN
    arms = [a for a in arms if a != 'O' or sp.odometry is not None]
    night = night_scenes(sp.cfg['base']) & set(sp.order)
    groups = sorted(sp.order)
    strata = {'all': set(groups), 'day': set(groups) - night, 'night': night}
    review = dict(split=split_name, tag=tag, scenes=len(groups), keyframes=len(sp.ego), night_scenes=len(night),
                  arms=list(arms), params=params.as_dict(),
                  constants=dict(VALID=VALID, X_MIN=X_MIN, R_MAX=R_MAX, R_IGNORE=R_IGNORE, MATCH=MATCH,
                                 LEAD_MATCH=LEAD_MATCH, MOVING=MOVING, MAX_GAP=MAX_GAP, TAUS=TAUS, SEED=SEED,
                                 DRAWS=DRAWS, MARGIN_D2=MARGIN_D2, NONINF=NONINF),
                  scripts={n: sha(Path(__file__).with_name(f'{n}.py')) for n in ('track58', 'eval58', 'ego58')},
                  inputs={str(p): sha(Path(p)) for p in sp.cfg['objects']})
    if sp.odometry is not None:
        review['inputs'][str(sp.cfg['odometry'])] = sha(Path(sp.cfg['odometry']))
        review['odometry'] = dict(json.loads(Path(sp.cfg['odometry']).read_bytes())['summary'],
                                  against_reference=odometry_errors(sp))
    outs, recs, track_rows, counts_by_arm = {}, {}, [], {}
    for arm in arms:
        o, h = arm_outputs(sp, arm, params)
        counts, r = tracking(sp, o, arm)
        outs[arm] = (o, h)
        recs[arm] = r
        counts_by_arm[arm] = counts
        for name, scenes in strata.items():
            if not scenes:
                continue
            row = dict(arm=arm, stratum=name, scenes=len(scenes), **summarize([counts[g] for g in sorted(scenes)]))
            if name == 'all':
                row.update(bootstrap_counts(counts, groups))
                for b in BINS:
                    tp = sum(counts[g][f'tp_{b}'] for g in groups)
                    row[f'recall_{b}'] = tp / max(sum(counts[g][f'gt_{b}'] for g in groups), 1)
                    row[f'precision_{b}'] = tp / max(tp + sum(counts[g][f'fp_{b}'] for g in groups), 1)
            track_rows.append(row)
        print(f'{arm}: tracking done', flush=True)
    # moving / static
    vel_arms = [a for a in arms if a in ('B', 'T', 'O')]
    if split_name == 'dev':
        taus = {a: best_tau(recs[a]) for a in vel_arms}
        tau = {a: v[0] for a, v in taus.items()}
        review['tau_scores'] = {a: {str(k): float(x) for k, x in v[1].items()} for a, v in taus.items()}
    else:
        check(TAU is not None and all(a in TAU for a in vel_arms), 'Moving thresholds not frozen')
        tau = {a: TAU[a] for a in vel_arms}
    review['tau'] = tau
    moving_rows = []
    finite = sum(1 for (t, i), v in sp.gt_velocity.items() if np.isfinite(v).all())
    for a in vel_arms:
        tab = moving_table(recs[a], tau[a])
        C = sum(tab.values(), np.zeros(4))
        moving_rows.append(dict(arm=a, comparison='own', tau=tau[a], balanced_accuracy=balanced(C),
                                moving_recall=C[0] / max(C[1], 1), static_recall=C[2] / max(C[3], 1),
                                moving=int(C[1]), static=int(C[3]), records=int(C[1] + C[3])))
    decisions = {}
    pairs = [('O', 'T', 'D2'), ('T', 'B', 'D3')]
    for a, b, name in pairs:
        if a in vel_arms and b in vel_arms:
            keys = paired_keys(recs[a], recs[b])
            ta, tb = moving_table(recs[a], tau[a], keys), moving_table(recs[b], tau[b], keys)
            point, lo, hi = bootstrap_ba(ta, tb, groups)
            Ca, Cb = sum(ta.values(), np.zeros(4)), sum(tb.values(), np.zeros(4))
            moving_rows.append(dict(arm=f'{a}-{b}', comparison=name, balanced_accuracy=point, lo=lo, hi=hi,
                                    ba_a=balanced(Ca), ba_b=balanced(Cb), moving=int(Ca[1]), static=int(Ca[3]),
                                    records=len(keys)))
            if split_name == 'test':
                ok = lo > -MARGIN_D2 if name == 'D2' else lo > 0
                decisions[name] = dict(difference=point, lo=lo, hi=hi, holds=bool(ok),
                                       conclusion=('odometry compensation not inferior to reference compensation'
                                                   if name == 'D2' else 'Kalman tracking classifies motion better')
                                       if ok else 'no evidence')
    review['tracking'] = track_rows
    review['moving'] = moving_rows
    write_csv(results / f'v58_{split_name}{tag}_tracking.csv', track_rows)
    write_csv(results / f'v58_{split_name}{tag}_moving.csv', moving_rows)
    if forecast:
        review.update(forecast_part(sp, outs, groups, night, params, results, tag))
        if split_name == 'test':
            s = review['forecast_summary'][0]
            closer = s['dev_T_minus_B_hi'] < 0
            harmless = s['ade_T_minus_B_hi'] < NONINF
            decisions['D1'] = dict(deviation=s['dev_T_minus_B'], deviation_lo=s['dev_T_minus_B_lo'],
                                   deviation_hi=s['dev_T_minus_B_hi'], ade=s['ade_T_minus_B'],
                                   ade_lo=s['ade_T_minus_B_lo'], ade_hi=s['ade_T_minus_B_hi'],
                                   holds=bool(closer and harmless),
                                   conclusion='tracked leads better than two-keyframe association'
                                   if closer and harmless else 'no evidence')
    review['decisions'] = decisions if split_name == 'test' else 'development only, no decision'
    path = results / f'v58_{split_name}{tag}_review.json'
    path.write_text(json.dumps(review, indent=2, allow_nan=False, default=float) + '\n', encoding='utf8',
                    newline='\n')
    try:
        from v5 import plot58
        plot58.figures(review, outs, sp, figures, split_name + tag)
    except Exception as e:  # figures are a convenience; the results above are already written
        print('figures skipped:', type(e).__name__, e)
    return review


def forecast_part(sp, outs, groups, night, params, results, tag):
    from v4 import lead45
    z = dict(np.load(Path('artifacts/v45/windows.npz')))
    mask = train_mask(z, sp)
    reproduced = lead45.reproduce(z)
    models = lead45.train(z['X'], z['B'], z['Y'], mask)
    sel, hist = windows_for(sp, z)
    XA = z['X'][sel]
    X = {'A': XA, 'B': lead_columns(sp, z, sel, hist, 'B')}
    lead_q = {}
    for arm in ('T', 'O', 'N'):
        if arm in outs:
            X[arm] = lead_columns(sp, z, sel, hist, arm, *outs[arm], raw=params.raw_history)
    if 'T' in outs:  # descriptive (v5/v58.md 8): leads only from tracks with a detection at t
        hits = {t: [r for r in v if r['hit']] for t, v in outs['T'][0].items()}
        X['Th'] = lead_columns(sp, z, sel, hist, 'T', hits, outs['T'][1], raw=params.raw_history)
    XC = XA.copy()
    XC[:, list(lead45.LEAD_COLS)] = 0.0
    X['C'] = XC
    matched = {}
    for arm in X:
        if arm not in ('A', 'C'):
            lead_q[arm], matched[arm] = lead_quality(X[arm], XA)
    Y, Bse = z['Y'][sel], z['B'][sel]
    run = [a for a in ('A', 'B', 'T', 'Th', 'C') if a in X]
    preds = {a: np.stack([lead45.predict(models[s], X[a], Bse) for s in lead45.SEEDS]) for a in run}
    err = {a: np.linalg.norm(p - Y[None], axis=3).mean(2).mean(0) for a, p in preds.items()}
    fde = {a: np.linalg.norm(p[:, :, -1] - Y[None, :, -1], axis=2).mean(0) for a, p in preds.items()}
    dev = {a: np.linalg.norm(preds[a] - preds['A'], axis=3).mean(2).mean(0) for a in run if a != 'A'}
    scene = z['names'][sel]
    gt_lead = XA[:, 12] > 0
    strata = dict(all=np.ones(len(sel), bool), gt_lead=gt_lead, gt_no_lead=~gt_lead, gt_dec=z['dec'][sel],
                  day=~np.isin(scene, sorted(night)), night=np.isin(scene, sorted(night)))
    summary = []
    names = ('ade_A', 'ade_B', 'ade_T', 'ade_C', 'fde_A', 'fde_B', 'fde_T', 'fde_C', 'dev_B', 'dev_T', 'dev_C',
             'ade_T_minus_B', 'dev_T_minus_B', 'ade_B_minus_C', 'dev_B_minus_C', 'ade_T_minus_C', 'dev_T_minus_C',
             'ade_Th_minus_B', 'dev_Th_minus_B')
    cols = np.column_stack([err['A'], err['B'], err['T'], err['C'], fde['A'], fde['B'], fde['T'], fde['C'],
                            dev['B'], dev['T'], dev['C'], err['T'] - err['B'], dev['T'] - dev['B'],
                            err['B'] - err['C'], dev['B'] - dev['C'], err['T'] - err['C'], dev['T'] - dev['C'],
                            err['Th'] - err['B'], dev['Th'] - dev['B']])
    for name, m in strata.items():
        if not m.any():
            continue
        pt, lo, hi = lead45.scene_bootstrap(cols[m], scene[m], sorted(set(scene[m])), seed=SEED, draws=DRAWS)
        summary.append(dict(stratum=name, windows=int(m.sum()), scenes=len(set(scene[m])),
                            **{k: float(v) for k, v in zip(names, pt)},
                            **{k + '_lo': float(v) for k, v in zip(names, lo)},
                            **{k + '_hi': float(v) for k, v in zip(names, hi)}))
    rows = []
    for n, i in enumerate(sel):
        r = dict(scene=scene[n], token=z['T'][i], night=bool(strata['night'][n]), gt_lead=bool(gt_lead[n]),
                 gt_dec=bool(z['dec'][i]), gt_px=XA[n, 13], gt_py=XA[n, 14], gt_vrel=XA[n, 16], gt_speed=XA[n, 20])
        for a in X:
            if a in ('A', 'C'):
                continue
            r.update({f'{a}_lead': bool(X[a][n, 12] > 0), f'{a}_px': X[a][n, 13], f'{a}_py': X[a][n, 14],
                      f'{a}_vrel': X[a][n, 16] if X[a][n, 15] > 0 else None,
                      f'{a}_speed': X[a][n, 20] if X[a][n, 19] > 0 else None, f'{a}_matched': bool(matched[a][n])})
        for a in run:
            r[f'ade_{a}'] = err[a][n]
            r[f'fde_{a}'] = fde[a][n]
            if a != 'A':
                r[f'dev_{a}'] = dev[a][n]
        rows.append(r)
    write_csv(results / f'v58_{sp.name}{tag}_windows.csv', rows)
    write_csv(results / f'v58_{sp.name}{tag}_summary.csv', summary)
    return dict(forecaster=dict(reproduced_frozen_val_ade=reproduced, training_windows=int(mask.sum()),
                                windows=len(sel)),
                lead_quality=lead_q, forecast_summary=summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', action='store_true', help='write results/v58_freeze.json (development only)')
    p.add_argument('--split', choices=tuple(SPLITS))
    p.add_argument('--arms', default=','.join(ARMS), help='comma-separated subset of D,B,T,O,N')
    p.add_argument('--no-forecast', action='store_true')
    p.add_argument('--tag', default='', help='suffix of the result file names')
    p.add_argument('--odometry', type=Path, help='ego58.json elsewhere than artifacts/v58/<split>/')
    p.add_argument('--results', type=Path, default=Path('results'))
    a = p.parse_args()
    if a.freeze:
        print(json.dumps(write_freeze(), indent=2))
        return
    check(a.split is not None, '--split is required')
    if a.split == 'test':
        check(Path('results/v58_dev_review.json').exists(), 'Run the development split first')
        check(a.arms == ','.join(ARMS) and not a.no_forecast and not a.tag, 'The test run uses every arm')
        verify_freeze()
    r = evaluate(a.split, tuple(a.arms.split(',')), not a.no_forecast, a.tag, a.results, odometry=a.odometry)
    for row in r['tracking']:
        if row['stratum'] == 'all':
            print(f"{row['arm']}: recall {row['recall']:.3f} precision {row['precision']:.3f} MOTA {row['mota']:.3f} "
                  f"IDF1 {row['idf1']:.3f} IDS {row['ids']}")
    for row in r['moving']:
        print('moving', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    if 'lead_quality' in r:
        for arm, q in r['lead_quality'].items():
            print(f"lead {arm}: matched {q['matched']}/{q['gt_lead']} missed {q['missed']} wrong {q['wrong']} "
                  f"false {q['false_lead']} F1 {q['f1']:.4f}")
        s = r['forecast_summary'][0]
        print(f"all windows: ADE A {s['ade_A']:.4f} B {s['ade_B']:.4f} T {s['ade_T']:.4f} C {s['ade_C']:.4f}; "
              f"dev T-B {s['dev_T_minus_B']:+.4f} [{s['dev_T_minus_B_lo']:+.4f}, {s['dev_T_minus_B_hi']:+.4f}]; "
              f"ADE T-B {s['ade_T_minus_B']:+.4f} [{s['ade_T_minus_B_lo']:+.4f}, {s['ade_T_minus_B_hi']:+.4f}]")
    print('decisions:', json.dumps(r['decisions']))


if __name__ == '__main__':
    main()
