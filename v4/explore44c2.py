"""V4.4c2 design evidence on development frames only. Reproduces every number in v4/v44c2.md section 2.

    python -m v4.explore44c2

Frames: the 12 V4.4b frames (artifacts/) and the 23 V4.4c test frames (artifacts/v44c/test), whose confirmatory
use ended with V4.4c. For every matched vehicle segment pair (results/v44c_<split>_pairs.csv) the mask's points are
split into arm G's depth clusters, and each cluster gets three candidate cues:

  implied height   median z * box height in pixels / f_y                        (the idea V4.4c proposed)
  ground ratio     median z / ground-contact depth of the mask's bottom          (v4.distance44c2.contact)
  leak             same-depth density around the box / density inside the mask  (v4.distance44c2.leak)
  interleave       mean near/far label changes per LiDAR scan line, against the farther clusters

and a label from the reference boxes: own, other (another box), free_near / free_far (no box, nearer / farther
than the matched box's visible surface). Candidate rules are then simulated: walk the clusters near to far, skip
flagged ones, abstain if all are flagged. An estimate counts as gross when |median z - reference visible-surface
camera z| > max(1.5, 0.15 * reference) (camera z here; the V4.4c2 runs use the planar definition).
Writes results/v44c2_dev_clusters.csv and artifacts/v44c2/dev_cues.png.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from v4.associate44b import masks_for, select
from v4.distance44c import Frames, write
from v4.distance44c2 import LEAK, RATIO, camera, clusters, contact, leak
from v4.failures44c import load_pairs
from v4.review44b import membership

SPLITS = (('dev', Path('artifacts')), ('test', Path('artifacts/v44c/test')))


def scan_lines(elevation):
    """Group points into LiDAR scan lines: sorted elevation angles split at gaps wider than 0.6 degrees."""
    order = np.argsort(elevation)
    label = np.zeros(len(elevation), int)
    for i, g in enumerate(np.split(order, np.flatnonzero(np.diff(elevation[order]) > 0.6) + 1)):
        label[g] = i
    return label


def interleave(points, near, far):
    idx = np.r_[near, far]
    lab = np.r_[np.zeros(len(near)), np.ones(len(far))]
    p = points[idx]
    line = scan_lines(np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]))))
    azimuth = np.arctan2(p[:, 1], p[:, 0])
    changes = []
    for l in np.unique(line):
        s = line == l
        if lab[s].min() != lab[s].max():
            changes.append(int((np.diff(lab[s][np.argsort(azimuth[s])]) != 0).sum()))
    return (float(np.mean(changes)) if changes else 0.0), len(changes)


def explore(split, root, pairs, frames):
    tasks = json.loads((root / 'v57/pilot/tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())['rows']
    ref = json.loads((root / 'v57/reference.json').read_bytes())
    members, points, out = {}, {}, []
    for p in pairs:
        if p['arm'] != 'G_mask_cluster' or p['label'] != 'vehicle' or p['source'] != 'segment':
            continue
        v, token, k = p['view'], p['scan'], p['box']
        if token not in members:
            with np.load(root / 'v57' / token / 'scan.npz') as f:
                points[token] = f['points']
                members[token] = membership(f['points'], f['world'], ref[token])[2]
        t = tasks[v]
        with np.load(root / 'v57' / token / (t['camera'] + '.npz')) as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        b = seg[v]['boxes'][p['instance']]
        w, h = seg[v]['size']
        mask = masks_for(root / 'v44a/segment' / f'{v:03}.npz', len(seg[v]['boxes']), h, w)[p['instance']]
        groups = clusters(z, select(uv, z, b['xyxy'], mask, 1)[1], 1)
        if (groups[0].size if groups else 0) != p['n']:
            raise ValueError(f'Cluster split differs from arm G: {split} view {v}')
        mine = members[token][k][ids]
        other = np.zeros(len(ids), bool)
        for j, m in enumerate(members[token]):
            if j != k:
                other |= m[ids]
        surface = float(np.median(z[mine]))
        K, c2e = camera(frames, token, t['camera'])
        zc = contact(mask, b['xyxy'], K, c2e)
        x1, y1, x2, y2 = b['xyxy']
        for rank, g in enumerate(groups):
            own, oth = mine[g].mean(), (other[g] & ~mine[g]).mean()
            depth = float(np.median(z[g]))
            kind = ('own' if own >= max(oth, 1 - own - oth) else 'other' if oth >= 1 - own - oth
                    else 'free_near' if depth < surface else 'free_far')
            far = np.concatenate(groups[rank + 1:]) if rank + 1 < len(groups) else np.zeros(0, int)
            inter, lines = interleave(points[token], ids[g], ids[far]) if len(far) else (0.0, 0)
            out.append(dict(split=split, scan=token, view=v, camera=t['camera'], instance=p['instance'], box=k,
                            category=b['category'], box_category=p['box_category'], rank=rank, clusters=len(groups),
                            n=int(g.size), z=depth, surface_z=surface, kind=kind, share_own=float(own),
                            implied_height=depth * (y2 - y1) / K[1, 1], contact=zc,
                            ratio=None if zc is None else depth / zc, leak=leak(uv, z, mask, b['xyxy'], g),
                            far_points=int(far.size), interleave=inter, shared_lines=lines))
    return out


def outcome(rows, flagged):
    """Walk each mask's clusters near to far, skip flagged ones; compare with arm G (the first cluster)."""
    masks = defaultdict(list)
    for r in rows:
        masks[(r['split'], r['view'], r['instance'])].append(r)
    bad = lambda c: abs(c['z'] - c['surface_z']) > max(1.5, .15 * c['surface_z'])
    o = Counter()
    for cs in masks.values():
        cs = sorted(cs, key=lambda r: r['rank'])
        pick = next((c for c in cs if not flagged(c)), None)
        g_ok, h_ok = not bad(cs[0]), pick is not None and not bad(pick)
        o['masks'] += 1
        o['G_ok'] += g_ok
        o['ok'] += h_ok
        o['abstain'] += pick is None
        o['gross'] += pick is not None and bad(pick)
        o['fixed'] += h_ok and not g_ok
        o['broken'] += g_ok and not h_ok
    return dict(o)


def describe(rows):
    cars = [r for r in rows if r['category'] == 'car']
    print('Cars: cluster cues by label (percentiles 5/25/50/75/95)')
    for kind in ('own', 'free_near', 'other', 'free_far'):
        s = [r for r in cars if r['kind'] == kind]
        q = lambda key, rs: np.percentile([r[key] for r in rs], [5, 25, 50, 75, 95]).round(2).tolist() if rs else '-'
        print(f"  {kind:9} n {len(s):3}  height {q('implied_height', s)}  ratio "
              f"{q('ratio', [r for r in s if r['ratio'] is not None])}  leak {q('leak', s)}  interleave "
              f"{q('interleave', [r for r in s if r['far_points']])}")
    near = [r['z'] / r['surface_z'] for r in cars if r['kind'] == 'free_near']
    print('  free_near depth / target visible-surface depth, median', round(float(np.median(near)), 2))
    g = outcome(rows, lambda c: False)
    print('Arm G:', g)
    print('Rule 1, implied height outside [lo, hi] (car; truck and bus x1.2 / x2):')
    lim = lambda c, lo, hi: (c['implied_height'] < lo * (1.2 if c['category'] in ('truck', 'bus') else 1)
                             or c['implied_height'] > hi * (2 if c['category'] in ('truck', 'bus') else 1))
    for lo in (0.5, 0.7, 0.9, 1.0, 1.1, 1.2):
        for hi in (2.3, 2.5, 3.0, 1e9):
            print(f'  lo {lo} hi {hi if hi < 1e8 else "none"}:',
                  outcome(rows, lambda r: r['category'] != 'person' and lim(r, lo, hi)))
    print('Rule 2, ground ratio < r and leak > l:')
    for r0 in (0.5, 0.6, 0.7, 0.8):
        for l0 in (0.3, 0.5, 0.75, -1):
            print(f'  r {r0} l {l0 if l0 >= 0 else "none"}:', outcome(rows, lambda c: c['ratio'] is not None and c['ratio'] < r0
                                                          and c['leak'] > l0))
    for l0 in (0.5, 0.75, 1.0):
        print(f'  leak only > {l0}:', outcome(rows, lambda c: c['leak'] > l0))
    print('Rule 3, interleave >= T on at least L shared scan lines:')
    for T in (2.5, 3, 4, 6):
        for L in (1, 2):
            print(f'  T {T} L {L}:', outcome(rows, lambda c: c['far_points'] >= 3 and c['shared_lines'] >= L
                                              and c['interleave'] >= T))
    print(f'Pre-registered (r {RATIO}, l {LEAK}):', outcome(rows, lambda c: c['ratio'] is not None
                                                             and c['ratio'] < RATIO and c['leak'] > LEAK))


def figure(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = {'own': ('#2a6fdb', 'o', 'own object'), 'free_near': ('#d1495b', 'x', 'unannotated, nearer'),
             'other': ('#8a8a8a', 's', 'another box'), 'free_far': ('#e0a030', '^', 'unannotated, farther')}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    cars = [r for r in rows if r['category'] == 'car' and r['ratio'] is not None]
    for kind, (color, marker, label) in style.items():
        s = [r for r in cars if r['kind'] == kind]
        axes[0].scatter([min(r['ratio'], 3) for r in s], [min(r['leak'], 4) for r in s], s=12, color=color,
                        marker=marker, label=f'{label} ({len(s)})', alpha=.8, linewidths=1)
    axes[0].fill_between([0, RATIO], LEAK, 4.2, color='#d1495b', alpha=.07, lw=0)
    axes[0].axvline(RATIO, color='#444', lw=.8, ls='--')
    axes[0].axhline(LEAK, color='#444', lw=.8, ls='--')
    axes[0].text(.03, 3.75, 'flagged as see-through', fontsize=8, color='#444')
    axes[0].set_xlabel('median depth / ground-contact depth (clipped at 3)')
    axes[0].set_ylabel('leak outside the mask (clipped at 4)')
    axes[0].set_title('Car clusters, development frames', fontsize=9)
    axes[0].legend(fontsize=7, loc='upper right', framealpha=.95)
    for kind in ('own', 'free_near'):
        color, _, label = style[kind]
        axes[1].hist([r['implied_height'] for r in rows if r['category'] == 'car' and r['kind'] == kind],
                     bins=np.arange(0, 3.01, .1), color=color, alpha=.6, label=label)
    axes[1].set_xlabel('implied height (m) = depth x box height / f')
    axes[1].set_ylabel('clusters')
    axes[1].set_title('Implied height does not separate them', fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    frames = Frames(Path('artifacts/v41'))
    rows = []
    for split, root in SPLITS:
        rows += explore(split, root, load_pairs(Path('results') / f'v44c_{split}_pairs.csv'), frames)
    write(Path('results/v44c2_dev_clusters.csv'), rows)
    print(len(rows), 'clusters in', len({(r['split'], r['view'], r['instance']) for r in rows}), 'matched vehicle masks')
    describe(rows)
    figure(rows, Path('artifacts/v44c2/dev_cues.png'))


if __name__ == '__main__':
    main()
