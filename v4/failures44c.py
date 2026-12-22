"""V4.4c failure analysis. Post hoc and descriptive: it explains failures, it does not change any result.

    python -m v4.failures44c --split test --root artifacts/v44c/test
    python -m v4.failures44c --split dev

For every matched pair that abstained or made a gross error on the primary definition, the arm's point set
is rebuilt with the same functions as v4.distance44c (and checked against the recorded point count) and
labelled by where its points lie:
  occluder_in_front   most points in no reference box and the estimate is too near (fence, railing, pole)
  background_behind   most points in no reference box and the estimate is too far
  other_object        most points inside a different reference box (any class, trailers included)
  own_object          most points inside the matched box, yet the error is gross
Writes results/v44c_<split>_failures.csv and failure sheets under artifacts/v44c/.
"""
import argparse, csv, json
from collections import Counter
from pathlib import Path
import numpy as np
from v4.associate44b import masks_for, select
from v4.distance44c import DEFS, PRIMARY, SEG_ARMS, nearest_cluster, write
from v4.review44b import membership

KINDS = ('abstain', 'occluder_in_front', 'background_behind', 'other_object', 'own_object')


def point_set(arm, uv, z, box, mask, cls):
    a, member, c, d = select(uv, z, box, mask, cls)
    return {'C_mask_depth': c, 'D_box_depth': d, 'G_mask_cluster': nearest_cluster(z, member, cls)}[arm], a


def kind_of(s, matched, other, err):
    """Label one failure from the membership of its selected points."""
    n = int(s.sum())
    if n == 0:
        return 'abstain', 0.0, 0.0, 0.0
    own, oth = float((s & matched).sum()) / n, float((s & other & ~matched).sum()) / n
    free = 1.0 - own - oth
    if own >= max(oth, free):
        return 'own_object', own, oth, free
    if oth >= free:
        return 'other_object', own, oth, free
    return ('occluder_in_front' if err < 0 else 'background_behind'), own, oth, free


def failures(root, pairs):
    tasks = json.loads((root / 'v57/pilot/tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())['rows']
    ref = json.loads((root / 'v57/reference.json').read_bytes())
    cache, rows, panels = {}, [], []
    for p in pairs:
        if p['arm'] not in SEG_ARMS or p['label'] != 'vehicle':
            continue
        failed = p['n'] == 0 or p['gross_' + PRIMARY]
        if not failed:
            continue
        v, token, k = p['view'], p['scan'], p['box']
        if token not in cache:
            with np.load(root / 'v57' / token / 'scan.npz') as f:
                pts, world = f['points'], f['world']
            cache[token] = membership(pts, world, ref[token])[2]
        members = cache[token]
        t = tasks[v]
        with np.load(root / 'v57' / token / (t['camera'] + '.npz')) as f:
            ids, uv, z = f['ids'], f['uv'], f['z']
        boxes = seg[v]['boxes']
        h, w = seg[v]['size'][1], seg[v]['size'][0]
        mask = masks_for(root / 'v44a/segment' / f'{v:03}.npz', len(boxes), h, w)[p['instance']]
        b = boxes[p['instance']]
        s, region = point_set(p['arm'], uv, z, b['xyxy'], mask, 2 if b['category'] == 'person' else 1)
        if int(s.sum()) != p['n']:
            raise ValueError(f'Rebuilt point set differs from the recorded one: view {v}, {p["arm"]}')
        matched = members[k][ids]
        other = np.zeros(len(ids), bool)
        for j, m in enumerate(members):
            if j != k:
                other |= m[ids]
        err = p['err_' + PRIMARY] or 0.0
        kind, own, oth, free = kind_of(s, matched, other, err)
        rows.append(dict(scan=token, view=v, camera=t['camera'], instance=p['instance'], box=k,
                         box_category=p['box_category'], band=p['band'], arm=p['arm'], kind=kind, n=p['n'],
                         ref=p['ref_' + PRIMARY], err=p['err_' + PRIMARY], share_matched_box=round(own, 3),
                         share_other_box=round(oth, 3), share_unannotated=round(free, 3),
                         median_z_selected=float(np.median(z[s])) if s.any() else None,
                         median_z_reference=float(np.median(z[matched]))))
        panels.append(dict(row=rows[-1], image=root / 'v57/pilot' / t['image'], box=b['xyxy'], mask=mask,
                           uv=uv, s=s, matched=matched, region=region))
    return rows, panels


def sheet(panels, path, title, limit=6):
    """Draw up to `limit` failures: mask outline, box, points of the matched reference box that were chosen
    (green) or missed (amber), chosen points outside it (red). Panels whose image is absent are skipped."""
    import cv2
    tiles = []
    for p in panels:
        if len(tiles) == limit or not p['image'].exists():
            continue
        img = cv2.imread(str(p['image']))
        x, y, r, b = [int(round(v)) for v in p['box']]
        X0, Y0, X1, Y1 = max(0, x - 50), max(0, y - 50), min(img.shape[1], r + 50), min(img.shape[0], b + 50)
        crop = img[Y0:Y1, X0:X1].copy()
        found, _ = cv2.findContours(p['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, [c - [X0, Y0] for c in found], -1, (255, 230, 0), 2, cv2.LINE_AA)
        cv2.rectangle(crop, (x - X0, y - Y0), (r - X0, b - Y0), (255, 255, 255), 1, cv2.LINE_AA)
        for i in np.flatnonzero(p['region'] | p['s']):
            col = ((80, 200, 60) if p['s'][i] else (0, 190, 255)) if p['matched'][i] else \
                  ((60, 60, 235) if p['s'][i] else None)
            if col:
                cv2.circle(crop, (int(p['uv'][i, 0] - X0), int(p['uv'][i, 1] - Y0)), 3, col, -1, cv2.LINE_AA)
        scale = 320 / crop.shape[0]
        if crop.shape[1] * scale > 560:
            scale = 560 / crop.shape[1]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        q = p['row']
        head = np.full((40, max(crop.shape[1], 430), 3), 24, np.uint8)
        err = '-' if q['err'] is None else f"{q['err']:+.1f} m"
        cv2.putText(head, f"view {q['view']} {q['camera']} {q['arm'].split('_')[0]} {q['kind']}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(head, f"ref {q['ref']:.1f} m  error {err}  n={q['n']}  unannotated {q['share_unannotated']:.0%}",
                    (6, 34), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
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
    cv2.putText(foot, title + '. green chosen reference point, amber missed reference point, red chosen point '
                'outside the matched box, cyan mask', (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .42, (235, 235, 235), 1,
                cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([out, foot]))
    return True


def load_pairs(path):
    out = []
    with path.open(encoding='utf-8') as f:
        for p in csv.DictReader(f):
            for k in list(p):
                if k.startswith(('ref_', 'est_', 'err_')):
                    p[k] = None if p[k] == '' else float(p[k])
                elif k.startswith('gross_'):
                    p[k] = None if p[k] == '' else p[k] == 'True'
            for k in ('view', 'instance', 'box', 'n'):
                p[k] = int(p[k])
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('dev', 'test'), required=True)
    ap.add_argument('--root', type=Path, default=Path('artifacts'))
    ap.add_argument('--results', type=Path, default=Path('results'))
    a = ap.parse_args()
    pairs = load_pairs(a.results / f'v44c_{a.split}_pairs.csv')
    rows, panels = failures(a.root, pairs)
    if not rows:
        print('no failures')
        return
    write(a.results / f'v44c_{a.split}_failures.csv', rows)
    tally = Counter((r['arm'], r['kind']) for r in rows)
    for arm in SEG_ARMS:
        print(f'{arm:16}', '  '.join(f'{k} {tally[(arm, k)]}' for k in KINDS))
    by_frame = Counter(r['scan'][:8] for r in rows if r['arm'] == 'C_mask_depth' and r['kind'] != 'abstain')
    print('C gross errors by frame:', dict(by_frame.most_common()))
    out = Path('artifacts/v44c') / f'{a.split}_failures'
    for kind in KINDS[1:]:
        pick = sorted([p for p in panels if p['row']['arm'] == 'C_mask_depth' and p['row']['kind'] == kind],
                      key=lambda p: -abs(p['row']['err'] or 0))
        if sheet(pick, out / f'C_{kind}.png', f'{a.split}: C, {kind}'):
            print('sheet', out / f'C_{kind}.png')
    only_g = {(p['row']['view'], p['row']['instance']) for p in panels if p['row']['arm'] == 'G_mask_cluster'
              and p['row']['kind'] != 'abstain'}
    ok_c = only_g - {(p['row']['view'], p['row']['instance']) for p in panels if p['row']['arm'] == 'C_mask_depth'}
    pick = [p for p in panels if p['row']['arm'] == 'G_mask_cluster' and (p['row']['view'], p['row']['instance']) in ok_c]
    if sheet(sorted(pick, key=lambda p: -abs(p['row']['err'] or 0)), out / 'G_only.png',
             f'{a.split}: G gross errors where C was fine'):
        print('sheet', out / 'G_only.png')


if __name__ == '__main__':
    main()
