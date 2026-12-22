"""V4.4c2 post hoc analysis: where arm H changed arm G's choice. Descriptive only; the decisions stand.

    python -m v4.failures44c2 --root artifacts/v44c2/test

From results/v44c2_test_pairs.csv alone it writes results/v44c2_test_changes.csv: every matched vehicle pair
where H's estimate differs from G's, with both outcomes (ok / gross / abstain) and the transition:
  fixed       G gross, H correct            removed   G gross, H abstains
  broken      G correct, H gross            dropped   G correct, H abstains       still_gross  both gross
Then, for the pairs whose frame data is present under ROOT, it rebuilds G's and H's point sets with the
V4.4c2 functions (checked against the recorded point counts), prints where H's points lie for every
broken or dropped pair (matched box / other box / no box) with the flagged cluster's ratio and leak,
and draws artifacts/v44c2/test_H_fixed.png and test_H_broken.png.
"""
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from v4 import distance44c as D
from v4 import distance44c2 as H
from v4.associate44b import masks_for
from v4.failures44c import load_pairs
from v4.review44b import membership

P = D.PRIMARY


def outcome(p):
    return 'abstain' if p['n'] == 0 else 'gross' if p['gross_' + P] else 'ok'


TRANSITION = {('gross', 'ok'): 'fixed', ('gross', 'abstain'): 'removed', ('ok', 'gross'): 'broken',
              ('ok', 'abstain'): 'dropped', ('gross', 'gross'): 'still_gross', ('ok', 'ok'): 'still_ok',
              ('abstain', 'ok'): 'gained', ('abstain', 'gross'): 'gained_gross'}


def changes(pairs):
    key = lambda p: (p['scan'], p['view'], p['instance'], p['box'])
    veh = [p for p in pairs if p['label'] == 'vehicle']
    g = {key(p): p for p in veh if p['arm'] == 'G_mask_cluster'}
    h = {key(p): p for p in veh if p['arm'] == H.ARM}
    rows = []
    for k in g:
        a, b = g[k], h[k]
        if a['n'] == b['n'] and a['est_' + P] == b['est_' + P]:
            continue
        rows.append(dict(scan=a['scan'], scene=a.get('scene'), view=a['view'], camera=a['camera'],
                         instance=a['instance'], box=k[3], box_category=a['box_category'], band=a['band'],
                         ref=a['ref_' + P], g_n=a['n'], g_err=a['err_' + P], g_outcome=outcome(a), h_n=b['n'],
                         h_err=b['err_' + P], h_outcome=outcome(b), transition=TRANSITION[(outcome(a), outcome(b))]))
    return rows


def rebuild(root, rows, frames):
    """Point sets and diagnostics for rows whose data is present; others are skipped."""
    tasks = json.loads((root / 'v57/pilot/tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())['rows']
    ref = json.loads((root / 'v57/reference.json').read_bytes())
    members, out = {}, []
    for r in rows:
        t = tasks[r['view']]
        files = [root / 'v57' / r['scan'] / 'scan.npz', root / 'v57' / r['scan'] / (t['camera'] + '.npz'),
                 root / 'v44a/segment' / f"{r['view']:03}.npz"]
        if not all(f.exists() for f in files):
            continue
        if r['scan'] not in members:
            with np.load(files[0]) as f:
                members[r['scan']] = membership(f['points'], f['world'], ref[r['scan']])[2]
        with np.load(files[1]) as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        b = seg[r['view']]['boxes'][r['instance']]
        w, h = seg[r['view']]['size']
        mask = masks_for(files[2], len(seg[r['view']]['boxes']), h, w)[r['instance']]
        K, c2e = H.camera(frames, r['scan'], t['camera'])
        sh, info = H.arm_h(uv, z, b['xyxy'], mask, 1, K, c2e)
        sg = D.nearest_cluster(z, H.select(uv, z, b['xyxy'], mask, 1)[1], 1)
        if int(sg.sum()) != r['g_n'] or int(sh.sum()) != r['h_n']:
            raise ValueError(f"Rebuilt point sets differ from the recorded ones: view {r['view']}")
        mine = members[r['scan']][r['box']][ids]
        other = np.zeros(len(ids), bool)
        for j, m in enumerate(members[r['scan']]):
            if j != r['box']:
                other |= m[ids]
        share = lambda s: (float((s & mine).sum() / max(s.sum(), 1)),
                           float((s & other & ~mine).sum() / max(s.sum(), 1)))
        out.append(dict(row=r, image=root / 'v57/pilot' / t['image'], box=b['xyxy'], mask=mask, uv=uv, sg=sg, sh=sh,
                        mine=mine, info=info, g_share=share(sg), h_share=share(sh)))
    return out


def where(share):
    own, other = share
    free = 1 - own - other
    return 'matched box' if own >= max(other, free) else 'other box' if other >= free else 'no box'


def sheet(panels, path, title, limit=6):
    """Mask outline (cyan), box (white), G's points (red), H's points (green), both (yellow)."""
    import cv2
    tiles = []
    for p in panels[:limit]:
        if not p['image'].exists():
            continue
        img = cv2.imread(str(p['image']))
        x, y, r, b = [int(round(v)) for v in p['box']]
        X0, Y0, X1, Y1 = max(0, x - 60), max(0, y - 60), min(img.shape[1], r + 60), min(img.shape[0], b + 60)
        crop = img[Y0:Y1, X0:X1].copy()
        found, _ = cv2.findContours(p['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, [c - [X0, Y0] for c in found], -1, (255, 230, 0), 2, cv2.LINE_AA)
        cv2.rectangle(crop, (x - X0, y - Y0), (r - X0, b - Y0), (255, 255, 255), 1, cv2.LINE_AA)
        for i in np.flatnonzero(p['sg'] | p['sh']):
            col = (0, 220, 255) if p['sg'][i] and p['sh'][i] else (60, 60, 235) if p['sg'][i] else (80, 200, 60)
            cv2.circle(crop, (int(p['uv'][i, 0] - X0), int(p['uv'][i, 1] - Y0)), 3, col, -1, cv2.LINE_AA)
        scale = min(300 / crop.shape[0], 520 / crop.shape[1])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        q = p['row']
        flag = next((c for c in p['info']['clusters'] if c['flagged']), None)
        e = lambda v: 'abstain' if v is None else f'{v:+.1f} m'
        head = np.full((58, max(crop.shape[1], 460), 3), 24, np.uint8)
        lines = [f"view {q['view']} {q['camera']}  {q['box_category'].split('.')[-1]}  ref {q['ref']:.1f} m  {q['transition']}",
                 f"G {e(q['g_err'])} (n={q['g_n']})   H {e(q['h_err'])} (n={q['h_n']})",
                 'flagged: ' + (f"ratio {flag['ratio']:.2f}  leak {flag['leak']:.2f}  depth {flag['z']:.1f} m"
                                if flag else 'none')]
        for j, s in enumerate(lines):
            cv2.putText(head, s, (6, 16 + 18 * j), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
        body = np.full((crop.shape[0], head.shape[1], 3), 24, np.uint8)
        body[:, :crop.shape[1]] = crop
        tiles.append(np.vstack([head, body]))
    if not tiles:
        return False
    wmax = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0)), constant_values=24) for t in tiles]
    rows = []
    for i in range(0, len(tiles), 2):
        pair = tiles[i:i + 2]
        hmax = max(t.shape[0] for t in pair)
        pair = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0)), constant_values=24) for t in pair]
        if len(pair) == 1:
            pair.append(np.full_like(pair[0], 24))
        rows.append(np.hstack([pair[0], np.full((hmax, 8, 3), 24, np.uint8), pair[1]]))
    out = np.vstack([np.vstack([r, np.full((8, r.shape[1], 3), 24, np.uint8)]) for r in rows])
    foot = np.full((28, out.shape[1], 3), 24, np.uint8)
    cv2.putText(foot, title + '. red: G only, green: H only, yellow: both, cyan: mask', (6, 19),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([out, foot]))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=H.TEST_ROOT)
    ap.add_argument('--results', type=Path, default=Path('results'))
    ap.add_argument('--base', type=Path, default=Path('artifacts/v41'))
    a = ap.parse_args()
    rows = changes(load_pairs(a.results / 'v44c2_test_pairs.csv'))
    D.write(a.results / 'v44c2_test_changes.csv', rows)
    tally = Counter(r['transition'] for r in rows)
    print(len(rows), 'matched vehicle pairs where H differs from G:', dict(tally.most_common()))
    print('by band:', {t: dict(Counter(r['band'] for r in rows if r['transition'] == t)) for t in sorted(tally)})
    panels = rebuild(a.root, rows, D.Frames(a.base))
    print(len(panels), 'of', len(rows), 'rebuilt from the frame data present')
    bad = [p for p in panels if p['row']['transition'] in ('broken', 'dropped')]
    for p in sorted(bad, key=lambda p: p['row']['ref']):
        q, flag = p['row'], next((c for c in p['info']['clusters'] if c['flagged']), None)
        print(f"  {q['transition']:8} ref {q['ref']:5.1f} m  G points: {where(p['g_share'])}  H points: "
              f"{'-' if q['h_n'] == 0 else where(p['h_share'])}  flagged ratio {flag['ratio']:.2f} leak {flag['leak']:.2f}")
    print('broken/dropped, where G\'s (correct) points lie:', dict(Counter(where(p['g_share']) for p in bad)))
    fixed = sorted([p for p in panels if p['row']['transition'] == 'fixed'], key=lambda p: p['row']['g_err'])
    out = Path('artifacts/v44c2')
    if sheet(fixed, out / 'test_H_fixed.png', 'test: G gross, H correct'):
        print('sheet', out / 'test_H_fixed.png')
    if sheet(sorted(bad, key=lambda p: p['row']['ref']), out / 'test_H_broken.png', 'test: G correct, H gross or abstains'):
        print('sheet', out / 'test_H_broken.png')


if __name__ == '__main__':
    main()
