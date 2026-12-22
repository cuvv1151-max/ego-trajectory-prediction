"""V4.4c2: arm H = arm G plus a see-through occluder check. Design and decision rules: v4/v44c2.md.

    python -m v4.distance44c2 --split dev     # 35 development frames: artifacts/ (V4.4b) and artifacts/v44c/test
    python -m v4.distance44c2 --split test    # 120 pre-registered frames under artifacts/v44c2/test

Arms C, D and G are computed by v4.distance44c unchanged; this module only adds H and the V4.4c2 statistics.
H walks arm G's depth clusters from near to far and takes the first one that is not flagged as see-through:

    flagged  <=>  median depth / ground-contact depth < RATIO  and  leak > LEAK

ground-contact depth: camera depth where the ray through the bottom of the mask meets the ego ground plane
(z = 0 in the camera's ego frame); not available when the box touches the image bottom or the ray misses the
ground, and then nothing is flagged. leak: density of same-depth points in a band around the box (sides and top,
mask pixels excluded) divided by the cluster's density inside the mask. No unflagged cluster: abstain.
Every estimate is computed before any reference box is read.
"""
import argparse, json
from pathlib import Path
import numpy as np
from v4 import distance44c as d44
from v4.associate44b import LABELS, WIDTH, check, masks_for, select, sha

ARM = 'H_mask_cluster_check'
ARMS = d44.SEG_ARMS + (ARM,)
RATIO, LEAK = 0.6, 0.5
SIDE, TOP, PAD = 0.25, 0.25, 0.5
SEED, DRAWS, NONINF, MARGIN = 45, 10000, 0.02, d44.MARGIN
PRIMARY = (ARM, 'G_mask_cluster')
REPLICATION = ('G_mask_cluster', 'C_mask_depth')
DESCRIPTIVE = (('C_mask_depth', 'D_box_depth'), (ARM, 'C_mask_depth'))
DEV_ROOTS = (Path('artifacts'), Path('artifacts/v44c/test'))
DEV_SCENES = ('scene-0804', 'scene-0821')
TEST_ROOT = Path('artifacts/v44c2/test')
SELECTION = Path('results/v44c2_test_selection.json')
MANIFEST = Path('artifacts/v41/manifest.jsonl')


def clusters(z, region, cls):
    """All depth clusters of the region with at least MIN_POINTS points, nearest first. The first one is arm G."""
    idx = np.flatnonzero(region)
    if len(idx) < d44.MIN_POINTS:
        return []
    order = idx[np.argsort(z[idx], kind='stable')]
    return [g for g in np.split(order, np.flatnonzero(np.diff(z[order]) > WIDTH[cls]) + 1) if len(g) >= d44.MIN_POINTS]


def ground_depth(K, c2e, u, v):
    """Camera depth at which the ray through pixel (u, v) meets the ground plane z = 0 of the ego frame."""
    ray = np.linalg.solve(np.asarray(K, float), [u, v, 1.0])
    dz = float(c2e[2, :3] @ ray)
    if dz >= 0:
        return np.inf
    t = -float(c2e[2, 3]) / dz
    return t if t > 0 else np.inf


def contact(mask, box, K, c2e):
    """Ground-contact depth of the mask's bottom (99th percentile row, mean column of its last three rows),
    or None when the box touches the image bottom or the ray misses the ground."""
    if box[3] >= mask.shape[0] - 1:
        return None
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    vb = float(np.percentile(rows, 99))
    z = ground_depth(K, c2e, float(cols[rows >= vb - 2].mean()), vb + 0.5)
    return z if np.isfinite(z) else None


def leak(uv, z, mask, box, group):
    """Same-depth point density around the box (SIDE of the width left and right, TOP of the height above,
    mask pixels excluded) over the cluster's point density inside the mask."""
    h, w = mask.shape
    x1, y1, x2, y2 = box
    lo_x, hi_x, lo_y = x1 - SIDE * (x2 - x1), x2 + SIDE * (x2 - x1), y1 - TOP * (y2 - y1)
    cx = (np.arange(w) + .5 >= lo_x) & (np.arange(w) + .5 < hi_x)
    ry = (np.arange(h) + .5 >= lo_y) & (np.arange(h) + .5 < y2)
    area = int(cx.sum()) * int(ry.sum()) - int(mask[np.ix_(ry, cx)].sum())
    u, v = np.floor(uv).astype(int).T
    near = (uv[:, 0] >= lo_x) & (uv[:, 0] < hi_x) & (uv[:, 1] >= lo_y) & (uv[:, 1] < y2) & ~mask[v, u]
    depth = (z >= z[group].min() - PAD) & (z <= z[group].max() + PAD)
    return (int((near & depth).sum()) / max(area, 1)) / (len(group) / max(int(mask.sum()), 1))


def arm_h(uv, z, box, mask, cls, K, c2e):
    """Point set of arm H and per-cluster diagnostics."""
    member = select(uv, z, box, mask, cls)[1]
    groups = clusters(z, member, cls)
    zc = contact(mask, box, K, c2e)
    out, info, chosen = np.zeros(len(z), bool), [], None
    for r, g in enumerate(groups):
        depth = float(np.median(z[g]))
        ratio = depth / zc if zc else None
        lk = leak(uv, z, mask, box, g)
        flagged = ratio is not None and ratio < RATIO and lk > LEAK
        info.append(dict(rank=r, n=int(g.size), z=depth, ratio=ratio, leak=lk, flagged=flagged))
        if chosen is None and not flagged:
            chosen = r
    if chosen is not None:
        out[groups[chosen]] = True
    return out, dict(contact=zc, clusters=info, chosen=chosen)


def camera(frames, token, cam):
    rows = {r['filename'].split('/')[1]: r for r in frames.subset[token]}
    cal = frames.cal[rows[cam]['calibrated_sensor_token']]
    return np.array(cal['camera_intrinsic'], float), frames.transform(cal)


def add_h(root, base, scans, objects):
    """Add arm H to every segment instance (in place); return one diagnostics row per cluster."""
    tasks = json.loads((root / 'v57/pilot/tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())['rows']
    frames = d44.Frames(base)
    flags = []
    for i, t in enumerate(tasks):
        mine = [o for o in objects if o['view'] == i and o['source'] == 'segment']
        if not mine:
            continue
        token, cam = t['token'], t['camera']
        w, h = seg[i]['size']
        with np.load(root / 'v57' / token / (cam + '.npz')) as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        masks = masks_for(root / 'v44a/segment' / f'{i:03}.npz', len(seg[i]['boxes']), h, w)
        K, c2e = camera(frames, token, cam)
        for o in mine:
            b = seg[i]['boxes'][o['instance']]
            s, info = arm_h(uv, z, b['xyxy'], masks[o['instance']], o['cls'], K, c2e)
            n = int(s.sum())
            if n:
                sz, sp = float(np.median(z[s])), float(np.median(scans[token]['planar'][ids[s]]))
                prior = d44.PRIOR[b['category']]
                o['est'][ARM] = dict(n=n, surface_camz=sz, surface_planar=sp, centre_camz=sz + prior,
                                     centre_planar=sp + prior)
            else:
                o['est'][ARM] = dict(n=0, **{k: None for k in d44.DEFS})
            g = o['est']['G_mask_cluster']['n']
            check(g == (info['clusters'][0]['n'] if info['clusters'] else 0), 'Cluster split differs from arm G')
            for c in info['clusters']:
                flags.append(dict(scan=token, view=i, camera=cam, instance=o['instance'], category=b['category'],
                                  contact=info['contact'], clusters=len(info['clusters']), chosen=info['chosen'],
                                  **c))
    return flags


def add_cover(pairs, cover, arm=ARM):
    """covered_<arm> for every reference box, by the same rule as v4.distance44c.score."""
    hit = {(p['scan'], p['box']) for p in pairs if p['arm'] == arm and p['n'] and not p['gross_' + d44.PRIMARY]}
    for c in cover:
        c['covered_' + arm] = (c['scan'], c['box']) in hit


def run(root, base, expected):
    tokens, scans, views, objects, _ = d44.estimate(root, base, expected)
    flags = add_h(root, base, scans, objects)
    print(f'{root}: {len(tokens)} frames, {len(views)} views, '
          f'{sum(o["source"] == "segment" for o in objects)} segment instances; estimates fixed', flush=True)
    pairs, cover, unmatched = d44.score(root, tokens, scans, views, objects)
    pairs = [p for p in pairs if p['arm'] in ARMS]
    add_cover(pairs, cover)
    return tokens, pairs, cover, unmatched, flags


def bootstrap(pairs, cover, groups, a, b, label='vehicle', seed=SEED, draws=DRAWS):
    """Scene resampling. Coverage difference, difference in the gross-error rate among estimates, and the
    difference in median absolute error on pairs where both arms have an estimate (primary definition)."""
    P = d44.PRIMARY
    key = lambda p: (p['scan'], p['view'], p['instance'], p['box'])
    ea = {key(p): p for p in pairs if p['arm'] == a and p['label'] == label}
    eb = {key(p): p for p in pairs if p['arm'] == b and p['label'] == label}
    stats, errs = [], []
    for g in groups:
        g = set(g)
        cv = [c for c in cover if c['scan'] in g and c['label'] == label and c['visible']]
        pa = [p for p in ea.values() if p['scan'] in g and p['err_' + P] is not None]
        pb = [p for p in eb.values() if p['scan'] in g and p['err_' + P] is not None]
        stats.append([len(cv), sum(c['covered_' + a] for c in cv), sum(c['covered_' + b] for c in cv),
                      len(pa), sum(bool(p['gross_' + P]) for p in pa), len(pb), sum(bool(p['gross_' + P]) for p in pb)])
        common = [k for k in ea if k[0] in g and k in eb and ea[k]['err_' + P] is not None
                  and eb[k]['err_' + P] is not None]
        errs.append(np.array([[abs(ea[k]['err_' + P]), abs(eb[k]['err_' + P])] for k in common]).reshape(-1, 2))
    S = np.array(stats, float)

    def measures(rows):
        s = S[rows].sum(0)
        x = np.concatenate([errs[j] for j in rows])
        return (s[1] / max(s[0], 1) - s[2] / max(s[0], 1),
                s[4] / max(s[3], 1) - s[6] / max(s[5], 1),
                float(np.median(x[:, 0]) - np.median(x[:, 1])) if len(x) else np.nan)

    point = measures(np.arange(len(groups)))
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(draws, len(groups)))
    draws_ = np.array([measures(r) for r in pick])
    ci = [np.nanpercentile(draws_[:, j], [2.5, 97.5]) if np.isfinite(draws_[:, j]).any() else (np.nan, np.nan)
          for j in range(3)]
    tot = S.sum(0)
    f = lambda v: None if v is None or not np.isfinite(v) else float(v)
    return dict(contrast=f'{a} minus {b}', label=label, scenes=len(groups), frames=sum(map(len, groups)),
                visible=int(tot[0]), covered_first=int(tot[1]), covered_second=int(tot[2]),
                estimates_first=int(tot[3]), gross_first=int(tot[4]), estimates_second=int(tot[5]),
                gross_second=int(tot[6]), coverage_diff=f(point[0]), coverage_lo=f(ci[0][0]), coverage_hi=f(ci[0][1]),
                gross_rate_diff=f(point[1]), gross_rate_lo=f(ci[1][0]), gross_rate_hi=f(ci[1][1]),
                common_pairs=int(sum(len(e) for e in errs)), mdae_diff=f(point[2]), mdae_lo=f(ci[2][0]),
                mdae_hi=f(ci[2][1]), draws=draws, seed=seed)


def decide(primary, replication):
    p, r = primary, replication
    fewer = p['gross_rate_hi'] is not None and p['gross_rate_hi'] < 0
    not_worse = p['coverage_lo'] is not None and p['coverage_lo'] > -NONINF
    close = p['mdae_hi'] is not None and p['mdae_hi'] < MARGIN
    rep = r['coverage_lo'] is not None and r['coverage_lo'] > 0 and r['mdae_hi'] is not None and r['mdae_hi'] < MARGIN
    return {p['contrast']: 'H better: fewer gross errors, coverage not worse' if fewer and not_worse and close
            else 'no evidence',
            p['contrast'] + ' (components)': dict(gross_rate_upper_below_0=fewer,
                                                  coverage_lower_above_minus_2pp=not_worse,
                                                  mdae_upper_below_0_2m=close),
            r['contrast'] + ' (V4.4c replication)': 'replicated' if rep else 'not replicated'}


def scenes(tokens, manifest=MANIFEST):
    scene = {}
    with Path(manifest).open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            scene[r['sample_token']] = r['scene']
    check(all(t in scene for t in tokens), 'Frame missing from the part-08 manifest')
    out = {}
    for t in tokens:
        out.setdefault(scene[t], []).append(t)
    return [out[s] for s in sorted(out)], {t: scene[t] for t in tokens}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=('dev', 'test'), required=True)
    p.add_argument('--base', type=Path, default=Path('artifacts/v41'))
    p.add_argument('--results', type=Path, default=Path('results'))
    a = p.parse_args()
    if a.split == 'test':
        sel = json.loads(SELECTION.read_bytes())
        roots = [(TEST_ROOT, [s['sample_token'] for s in sel['samples']])]
    else:
        old = json.loads(Path('results/v44c_test_selection.json').read_bytes())
        roots = [(DEV_ROOTS[0], None), (DEV_ROOTS[1], [s['sample_token'] for s in old['samples']])]
    tokens, pairs, cover, unmatched, flags, refs, per_root = [], [], [], [], [], [], []
    for root, expected in roots:
        t, pr, cv, um, fl = run(root, a.base, expected)
        per_root.append(t)
        tokens += t
        pairs += pr
        cover += cv
        unmatched += um
        flags += fl
        refs.append(dict(root=str(root), frames=len(t), reference_sha256=sha(root / 'v57/reference.json'),
                         segment_predictions_sha256=sha(root / 'v44a/segment/predictions.json')))
    groups, scene = scenes(tokens)
    if a.split == 'dev':
        check(sorted({scene[t] for t in per_root[0]}) == sorted(DEV_SCENES), 'Expected the V4.4b frames of '
              + ', '.join(DEV_SCENES))
    for r in pairs:
        r['scene'] = scene[r['scan']]
    rows, cov = d44.summarize(pairs, cover, ARMS)
    boot = [bootstrap(pairs, cover, groups, *c) for c in (PRIMARY, REPLICATION) + DESCRIPTIVE]
    persons = [bootstrap(pairs, cover, groups, *PRIMARY, label='person')]
    out = a.results
    d44.write(out / f'v44c2_{a.split}_pairs.csv', pairs)
    d44.write(out / f'v44c2_{a.split}_summary.csv', rows)
    d44.write(out / f'v44c2_{a.split}_coverage.csv', cov)
    d44.write(out / f'v44c2_{a.split}_flags.csv', flags)
    if unmatched:
        d44.write(out / f'v44c2_{a.split}_unmatched.csv', unmatched)
    d44.figure(pairs, Path('artifacts/v44c2') / f'{a.split}_errors.png', ('C_mask_depth', 'G_mask_cluster', ARM))
    review = dict(split=a.split, frames=len(tokens), scenes=len(groups), script=sha(Path(__file__)),
                  distance44c=sha(Path(d44.__file__)), roots=refs, constants=dict(RATIO=RATIO, LEAK=LEAK, SIDE=SIDE,
                  TOP=TOP, PAD=PAD, NONINF=NONINF, MARGIN=MARGIN), bootstrap=boot, persons_descriptive=persons,
                  decisions='development only, no decision' if a.split == 'dev' else decide(boot[0], boot[1]))
    (out / f'v44c2_{a.split}_review.json').write_text(json.dumps(review, indent=2, allow_nan=False) + '\n',
                                                      encoding='utf8', newline='\n')
    for r in cov:
        if r['band'] == 'all':
            print(f"{r['label']:8}{r['arm']:21} visible {r['visible']:4} matched {r['matched']:4} covered "
                  f"{r['covered']:4}  coverage {r['coverage'] if r['coverage'] is None else round(r['coverage'], 3)}")
    for r in rows:
        if r['band'] == 'all' and r['definition'] == d44.PRIMARY:
            md = '-' if r['mdae'] is None else f"{r['mdae']:.2f}"
            p9 = '-' if r['p90'] is None else f"{r['p90']:.2f}"
            print(f"{r['label']:8}{r['arm']:21} est {r['estimated']:4} gross {r['gross']:3} abstain {r['abstained']:3} "
                  f"MdAE {md:>6} P90 {p9:>6}")
    for b in boot:
        r3 = lambda v: None if v is None else round(v, 3)
        print(b['contrast'], '| coverage', r3(b['coverage_diff']), [r3(b['coverage_lo']), r3(b['coverage_hi'])],
              '| gross rate', r3(b['gross_rate_diff']), [r3(b['gross_rate_lo']), r3(b['gross_rate_hi'])],
              '| MdAE', r3(b['mdae_diff']), [r3(b['mdae_lo']), r3(b['mdae_hi'])])
    print('decisions:', review['decisions'])


if __name__ == '__main__':
    main()
