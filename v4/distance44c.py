"""V4.4c distance estimation from associated LiDAR points. Design and decision rules: v4/v44c.md.

    python -m v4.distance44c --split dev                              # the V4.4b frames under artifacts/
    python -m v4.distance44c --split test --root artifacts/v44c/test   # held-out frames (v4/prepare44c.py)

ROOT uses the V4.4b layout: v57/pilot/tasks.json, v57/<token>/{scan,CAM_*}.npz, v57/reference.json,
v44a/segment/predictions.json with NNN.npz masks, and optionally v44a/detect/predictions.json.
Calibration and poses come from artifacts/v41. Every estimate is computed before reference.json is read.
"""
import argparse, csv, hashlib, json, os
from pathlib import Path
import numpy as np
from v4.associate44b import LABELS, WEIGHT, WIDTH, check, masks_for, select, sha, validate
from v4.audit import CAMS
from v4.review44b import DET_WEIGHT, box_class, membership

SEG_ARMS = ('C_mask_depth', 'D_box_depth', 'G_mask_cluster')
DET_ARMS = ('F_det_box_depth',)
DEFS = ('surface_camz', 'surface_planar', 'centre_camz', 'centre_planar')
PRIMARY = 'surface_planar'
PRIOR = {'car': 1.6, 'truck': 2.3, 'bus': 2.3, 'motorcycle': 0.7, 'person': 0.35}   # half-depth, metres
BANDS = (0, 10, 20, 30, 50)
MIN_POINTS = 3
SEED, DRAWS, MARGIN = 44, 10000, 0.2
CONTRASTS = (('C_mask_depth', 'D_box_depth'), ('G_mask_cluster', 'C_mask_depth'))


def band(d):
    lo = [b for b in BANDS if d >= b][-1]
    hi = {0: 10, 10: 20, 20: 30, 30: 50, 50: None}[lo]
    return f'{lo}-{hi}' if hi else f'{lo}+'


def gross(err, ref):
    return abs(err) > max(1.5, 0.15 * abs(ref))


def nearest_cluster(z, region, cls):
    """Arm G: split the region's depths at gaps wider than WIDTH[cls]; keep the nearest cluster
    with at least MIN_POINTS points; abstain (all False) when there is none."""
    out = np.zeros(len(z), bool)
    idx = np.flatnonzero(region)
    if len(idx) < MIN_POINTS:
        return out
    order = idx[np.argsort(z[idx], kind='stable')]
    for group in np.split(order, np.flatnonzero(np.diff(z[order]) > WIDTH[cls]) + 1):
        if len(group) >= MIN_POINTS:
            out[group] = True
            return out
    return out


def greedy(candidates):
    """One-to-one matching. candidates: (count, instance, box); largest count first,
    ties to the lower instance index, then the lower box index."""
    used_i, used_k, out = set(), set(), []
    for c, i, k in sorted(candidates, key=lambda t: (-t[0], t[1], t[2])):
        if i not in used_i and k not in used_k:
            out.append((i, k, c))
            used_i.add(i)
            used_k.add(k)
    return out


class Frames:
    """Official calibration and poses for one sample (artifacts/v41)."""

    def __init__(self, base):
        from v4.audit import transform
        self.transform = transform
        self.subset, self.poses = json.loads((base / 'subset.json').read_bytes())
        self.cal = {r['token']: r for r in json.loads((base / 'meta/calibrated_sensor.json').read_bytes())}

    def sample(self, token):
        T = self.transform
        rows = {r['filename'].split('/')[1]: r for r in self.subset[token]}
        laser = rows['LIDAR_TOP']
        l2e = T(self.cal[laser['calibrated_sensor_token']])
        e2w = T(self.poses[laser['ego_pose_token']])
        c2w = {c: T(self.poses[rows[c]['ego_pose_token']]) @ T(self.cal[rows[c]['calibrated_sensor_token']])
               for c in CAMS}
        return dict(l2e=l2e, e2w=e2w, c2w=c2w, files={c: Path(r['filename']).name for c, r in rows.items()})


def planar(points, l2e):
    e = points @ l2e[:3, :3].T + l2e[:3, 3]
    return np.hypot(e[:, 0], e[:, 1])


def load_predictions(root, tasks):
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())
    check(seg['task'] == 'segment' and seg['sha256'] == WEIGHT, 'Unexpected segment model')
    check([r['task'] for r in seg['rows']] == tasks, 'Segment rows do not match tasks')
    det = None
    path = root / 'v44a/detect/predictions.json'
    if path.exists():
        d = json.loads(path.read_bytes())
        if d.get('task') == 'detect' and d.get('sha256') == DET_WEIGHT and [r['task'] for r in d['rows']] == tasks:
            det = d['rows']
        else:
            print('Detector predictions present but not the pinned model or not aligned: F skipped', flush=True)
    return seg['rows'], det


def estimate(root, base, expected=None):
    """Per-instance point sets and distance estimates for every arm. Never reads references."""
    kit = root / 'v57/pilot'
    tasks = json.loads((kit / 'tasks.json').read_bytes())
    seg, det = load_predictions(root, tasks)
    tokens = list(dict.fromkeys(t['token'] for t in tasks))
    if expected is not None:
        check(set(tokens) == set(expected) and len(tasks) == 6 * len(expected), 'Frames differ from the expected list')
    frames = Frames(base)
    scans, views, objects = {}, [], []
    for token in tokens:
        idx = [i for i, t in enumerate(tasks) if t['token'] == token]
        check(len(idx) == 6 and {tasks[i]['camera'] for i in idx} == set(CAMS), 'Camera mismatch')
        with np.load(root / 'v57' / token / 'scan.npz') as f:
            points, world = f['points'], f['world']
        fr = frames.sample(token)
        check(np.allclose(fr['e2w'] @ fr['l2e'], world, atol=1e-6), 'Scan pose differs from the official poses')
        scans[token] = dict(points=points, world=world, planar=planar(points, fr['l2e']), **fr)
    for i, t in enumerate(tasks):
        token, camera = t['token'], t['camera']
        image = kit / t['image']
        check(sha(image) == t['sha256'] and Path(t['image']).name == scans[token]['files'][camera], 'Bad image ' + str(i))
        w, h = seg[i]['size']
        with np.load(root / 'v57' / token / (camera + '.npz')) as f:
            check(f['size'].tolist() == [w, h], 'Image size mismatch')
            ids, uv, z = f['ids'], f['uv'], f['z']
        validate(ids, uv, z, w, h, len(scans[token]['points']))
        views.append(dict(index=i, scan=token, camera=camera, ids=ids, z=z))
        masks = masks_for(root / 'v44a/segment' / f'{i:03}.npz', len(seg[i]['boxes']), h, w)
        blank = np.zeros((h, w), bool)
        sources = [('segment', seg[i]['boxes'])] + ([('detect', det[i]['boxes'])] if det else [])
        for source, boxes in sources:
            for j, b in enumerate(boxes):
                check(b['category'] in PRIOR, 'Unexpected class')
                cls = 2 if b['category'] == 'person' else 1
                mask = masks[j] if source == 'segment' else blank
                a, member, c, d = select(uv, z, b['xyxy'], mask, cls)
                sets = (dict(C_mask_depth=c, D_box_depth=d, G_mask_cluster=nearest_cluster(z, member, cls))
                        if source == 'segment' else dict(F_det_box_depth=d))
                est = {}
                for arm, s in sets.items():
                    n = int(s.sum())
                    if n == 0:
                        est[arm] = dict(n=0, **{k: None for k in DEFS})
                        continue
                    sz = float(np.median(z[s]))
                    sp = float(np.median(scans[token]['planar'][ids[s]]))
                    prior = PRIOR[b['category']]
                    est[arm] = dict(n=n, surface_camz=sz, surface_planar=sp, centre_camz=sz + prior,
                                    centre_planar=sp + prior)
                objects.append(dict(view=i, scan=token, camera=camera, source=source, instance=j,
                                    category=b['category'], cls=cls, label=LABELS[cls], region=a, est=est))
    return tokens, scans, views, objects, det is not None


def score(root, tokens, scans, views, objects):
    """Match instances to reference boxes and compare. Reference boxes are read here only."""
    from v5.fusion57 import reference
    annotations = json.loads((root / 'v57/reference.json').read_bytes())
    pairs, cover, unmatched = [], [], []
    for token in tokens:
        sc, ann = scans[token], annotations[token]
        first, scored, members, flags, _ = membership(sc['points'], sc['world'], ann)
        check(np.array_equal(flags, reference(sc['points'], sc['world'], ann)), 'Reference geometry differs')
        classes = [box_class(r['category']) for r in ann]
        centre_e = [np.linalg.solve(sc['e2w'], np.r_[r['translation'], 1.0])[:3] for r in ann]
        centre_planar = [float(np.hypot(c[0], c[1])) for c in centre_e]
        seen_any = {k: False for k in range(len(ann))}
        matched = {k: set() for k in range(len(ann))}        # sources that matched box k somewhere
        covered = {k: set() for k in range(len(ann))}        # arms that covered box k somewhere
        for v in [v for v in views if v['scan'] == token]:
            ids, z = v['ids'], v['z']
            vis = {k: members[k][ids] for k in range(len(ann)) if classes[k] and members[k][ids].sum() >= MIN_POINTS}
            for k in vis:
                seen_any[k] = True
            centre_c = {k: float(np.linalg.solve(sc['c2w'][v['camera']], np.r_[ann[k]['translation'], 1.0])[2])
                        for k in vis}
            for source in ('segment', 'detect'):
                insts = [o for o in objects if o['view'] == v['index'] and o['source'] == source]
                cands = []
                for o in insts:
                    for k, m in vis.items():
                        c = int((m & o['region']).sum())
                        if classes[k] == o['cls'] and c >= MIN_POINTS and c >= .5 * m.sum():
                            cands.append((c, o['instance'], k))
                done = greedy(cands)
                hit = {i for i, _, _ in done}
                for o in insts:
                    if o['instance'] not in hit:
                        trailer = any(int((members[k][ids] & o['region']).sum()) >= MIN_POINTS
                                      for k, r in enumerate(ann) if r['category'] == 'vehicle.trailer')
                        unmatched.append(dict(scan=token, view=v['index'], camera=v['camera'], source=source,
                                              instance=o['instance'], category=o['category'], label=o['label'],
                                              trailer=trailer))
                for i, k, c in done:
                    o = next(o for o in insts if o['instance'] == i)
                    m = vis[k]
                    ref = dict(surface_camz=float(np.median(z[m])),
                               surface_planar=float(np.median(sc['planar'][ids[m]])),
                               centre_camz=centre_c[k], centre_planar=centre_planar[k])
                    matched[k].add(source)
                    for arm, e in o['est'].items():
                        row = dict(scan=token, view=v['index'], camera=v['camera'], source=source, instance=i,
                                   category=o['category'], label=o['label'], box=k, box_category=ann[k]['category'],
                                   visible_points=int(m.sum()), matched_points=c, band=band(centre_planar[k]),
                                   arm=arm, n=e['n'])
                        for d in DEFS:
                            row['ref_' + d] = ref[d]
                            row['est_' + d] = e[d]
                            row['err_' + d] = None if e[d] is None else e[d] - ref[d]
                            row['gross_' + d] = None if e[d] is None else gross(e[d] - ref[d], ref[d])
                        if e['n'] and not row['gross_' + PRIMARY]:
                            covered[k].add(arm)
                        pairs.append(row)
        for k, r in enumerate(ann):
            if classes[k]:
                cover.append(dict(scan=token, box=k, category=r['category'], label=LABELS[classes[k]],
                                  centre_planar=centre_planar[k], band=band(centre_planar[k]), visible=seen_any[k],
                                  matched_segment='segment' in matched[k], matched_detect='detect' in matched[k],
                                  **{'covered_' + a: a in covered[k] for a in SEG_ARMS + DET_ARMS}))
    return pairs, cover, unmatched


def summarize(pairs, cover, arms):
    rows, cov = [], []
    for label in LABELS.values():
        for arm in arms:
            for b in ('all',) + tuple(band(x) for x in BANDS):
                sub = [p for p in pairs if p['arm'] == arm and p['label'] == label and (b == 'all' or p['band'] == b)]
                for d in DEFS:
                    errs = np.array([p['err_' + d] for p in sub if p['err_' + d] is not None], float)
                    ae = np.abs(errs)
                    grossn = sum(bool(p['gross_' + d]) for p in sub if p['gross_' + d] is not None)
                    abstain = sum(p['n'] == 0 for p in sub)
                    rows.append(dict(label=label, arm=arm, band=b, definition=d, matched=len(sub), estimated=len(errs),
                                     abstained=abstain, mdae=float(np.median(ae)) if len(ae) else None,
                                     p90=float(np.percentile(ae, 90)) if len(ae) else None,
                                     bias=float(np.median(errs)) if len(errs) else None,
                                     gross=grossn, failures=abstain + grossn))
                vis = [c for c in cover if c['label'] == label and c['visible'] and (b == 'all' or c['band'] == b)]
                src = 'matched_detect' if arm in DET_ARMS else 'matched_segment'
                cov.append(dict(label=label, arm=arm, band=b, visible=len(vis), matched=sum(c[src] for c in vis),
                                covered=sum(c['covered_' + arm] for c in vis),
                                coverage=sum(c['covered_' + arm] for c in vis) / len(vis) if vis else None))
    return rows, cov


def bootstrap(pairs, cover, tokens, a, b, label='vehicle', seed=SEED, draws=DRAWS):
    """Whole-frame resampling: coverage difference and the difference in median absolute
    error on pairs where both arms have an estimate (primary definition)."""
    vis = np.array([sum(c['visible'] for c in cover if c['scan'] == t and c['label'] == label) for t in tokens], float)
    ca = np.array([sum(c['visible'] and c['covered_' + a] for c in cover if c['scan'] == t and c['label'] == label)
                   for t in tokens], float)
    cb = np.array([sum(c['visible'] and c['covered_' + b] for c in cover if c['scan'] == t and c['label'] == label)
                   for t in tokens], float)
    key = lambda p: (p['scan'], p['view'], p['instance'], p['box'])
    ea = {key(p): p['err_' + PRIMARY] for p in pairs if p['arm'] == a and p['label'] == label}
    eb = {key(p): p['err_' + PRIMARY] for p in pairs if p['arm'] == b and p['label'] == label}
    common = [k for k in ea if k in eb and ea[k] is not None and eb[k] is not None]
    per = [np.array([[abs(ea[k]), abs(eb[k])] for k in common if k[0] == t]).reshape(-1, 2) for t in tokens]
    pick = np.random.default_rng(seed).integers(0, len(tokens), size=(draws, len(tokens)))
    cov_d = ca[pick].sum(1) / np.maximum(vis[pick].sum(1), 1) - cb[pick].sum(1) / np.maximum(vis[pick].sum(1), 1)
    md = []
    for row in pick:
        x = np.concatenate([per[j] for j in row])
        md.append(np.median(x[:, 0]) - np.median(x[:, 1]) if len(x) else np.nan)
    allx = np.concatenate(per) if common else np.zeros((0, 2))
    est_cov = ca.sum() / max(vis.sum(), 1) - cb.sum() / max(vis.sum(), 1)
    est_md = float(np.median(allx[:, 0]) - np.median(allx[:, 1])) if len(allx) else None
    lo_c, hi_c = np.percentile(cov_d, [2.5, 97.5])
    lo_m, hi_m = np.nanpercentile(md, [2.5, 97.5]) if len(allx) else (None, None)
    better = bool(lo_c > 0 and hi_m is not None and hi_m < MARGIN)
    return dict(contrast=f'{a} minus {b}', label=label, frames=len(tokens), visible=int(vis.sum()),
                coverage_diff=float(est_cov), coverage_lo=float(lo_c), coverage_hi=float(hi_c),
                common_pairs=len(common), mdae_diff=est_md, mdae_lo=None if lo_m is None else float(lo_m),
                mdae_hi=None if hi_m is None else float(hi_m), first_better=better, draws=draws, seed=seed)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def figure(pairs, path, arms):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed: figure skipped', flush=True)
        return False
    fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 4), sharex=True, sharey=True)
    for ax, arm in zip(np.atleast_1d(axes), arms):
        sub = [p for p in pairs if p['arm'] == arm and p['label'] == 'vehicle']
        ok = [p for p in sub if p['err_' + PRIMARY] is not None]
        ref = np.array([p['ref_' + PRIMARY] for p in ok])
        err = np.array([p['err_' + PRIMARY] for p in ok])
        bad = np.array([bool(p['gross_' + PRIMARY]) for p in ok], bool)
        ax.axhline(0, color='#888', lw=1)
        xs = np.linspace(0, max(ref.max() if len(ref) else 60, 60), 50)
        lim = np.maximum(1.5, .15 * xs)
        ax.fill_between(xs, -lim, lim, color='#2a6fdb', alpha=.08, lw=0)
        ax.scatter(ref[~bad], err[~bad], s=12, color='#2a6fdb')
        ax.scatter(ref[bad], np.clip(err[bad], -8, 8), s=16, color='#d1495b', marker='x')
        ab = sum(p['n'] == 0 for p in sub)
        ax.set_title(f'{arm}\n{len(ok)} estimates, {bad.sum()} gross, {ab} abstained', fontsize=9)
        ax.set_xlabel('reference visible-surface planar distance (m)')
        ax.set_ylim(-8, 8)
    np.atleast_1d(axes)[0].set_ylabel('error (m), clipped to ±8')
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=('dev', 'test'), required=True)
    p.add_argument('--root', type=Path, default=Path('artifacts'))
    p.add_argument('--base', type=Path, default=Path('artifacts/v41'))
    p.add_argument('--results', type=Path, default=Path('results'))
    a = p.parse_args()
    if a.split == 'test':
        sel = json.loads(Path('results/v44c_test_selection.json').read_bytes())
        expected = [s['sample_token'] for s in sel['samples']]
    else:
        expected = list(dict.fromkeys(t['token'] for t in json.loads((a.root / 'v57/pilot/tasks.json').read_bytes())))
        check(len(expected) == 12, 'Expected the 12 V4.4b frames')
    tokens, scans, views, objects, have_det = estimate(a.root, a.base, expected)
    arms = SEG_ARMS + (DET_ARMS if have_det else ())
    print(f'{a.split}: {len(tokens)} frames, {len(views)} views, '
          f'{sum(o["source"] == "segment" for o in objects)} segment and '
          f'{sum(o["source"] == "detect" for o in objects)} detector instances; estimates fixed', flush=True)
    pairs, cover, unmatched = score(a.root, tokens, scans, views, objects)
    pairs = [x for x in pairs if x['arm'] in arms]
    rows, cov = summarize(pairs, cover, arms)
    boot = [bootstrap(pairs, cover, tokens, x, y) for x, y in CONTRASTS]
    out = a.results
    write(out / f'v44c_{a.split}_pairs.csv', pairs)
    write(out / f'v44c_{a.split}_summary.csv', rows)
    write(out / f'v44c_{a.split}_coverage.csv', cov)
    if unmatched:
        write(out / f'v44c_{a.split}_unmatched.csv', unmatched)
    fig = figure(pairs, a.root / 'v44c' / f'{a.split}_errors.png' if a.split == 'test'
                 else Path('artifacts/v44c') / 'dev_errors.png', arms)
    summary = dict(split=a.split, frames=len(tokens), views=len(views), detector=have_det,
                   script=sha(Path(__file__)), reference_sha256=sha(a.root / 'v57/reference.json'),
                   segment_predictions_sha256=sha(a.root / 'v44a/segment/predictions.json'),
                   bootstrap=boot, decisions=('development only, no decision' if a.split == 'dev' else
                                              {b['contrast']: 'first better' if b['first_better'] else 'no evidence'
                                               for b in boot}))
    (out / f'v44c_{a.split}_review.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                                     encoding='utf8', newline='\n')
    for r in cov:
        if r['band'] == 'all':
            print(f"{r['label']:8}{r['arm']:17} visible {r['visible']:4} matched {r['matched']:4} covered {r['covered']:4}"
                  f"  coverage {r['coverage'] if r['coverage'] is None else round(r['coverage'], 3)}")
    for r in rows:
        if r['band'] == 'all' and r['definition'] in DEFS and r['label'] == 'vehicle':
            md = '-' if r['mdae'] is None else f"{r['mdae']:.2f}"
            p9 = '-' if r['p90'] is None else f"{r['p90']:.2f}"
            print(f"vehicle {r['arm']:17}{r['definition']:15} est {r['estimated']:4} MdAE {md:>6} P90 {p9:>6} "
                  f"failures {r['failures']}")
    for b in boot:
        print(b['contrast'], 'coverage', round(b['coverage_diff'], 4), [round(b['coverage_lo'], 4), round(b['coverage_hi'], 4)],
              'MdAE', b['mdae_diff'] and round(b['mdae_diff'], 3), [b['mdae_lo'] and round(b['mdae_lo'], 3),
                                                                     b['mdae_hi'] and round(b['mdae_hi'], 3)])
    print('decisions:', summary['decisions'])


if __name__ == '__main__':
    main()
