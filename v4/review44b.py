"""V4.4b review: detector reference arms, instance and object scores, bootstrap, failure views.

Run from the repo root after v4.associate44b:
    python -m v4.review44b --run artifacts/v44b/run_xxxxxxxx
All selections are fixed and checked against the run first. Reference boxes are read after that.
Design and decision rules: v4/v44b_review.md.
"""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
from v4.associate44b import (ARMS, CAMS, LABELS, WEIGHT, check, count, masks_for, select,
                             sha, stats, validate)

DET_WEIGHT = '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
DET_ARMS = ('E_det_box', 'F_det_box_depth')
ALL_ARMS = ARMS + DET_ARMS
EXCLUDED = ('vehicle.bicycle', 'vehicle.trailer')
BINS = (0, 50, 100, 200)          # box height in pixels, 1600 x 900 images
OUTCOMES = ('correct', 'excluded', 'wrong_class', 'mixed', 'empty')
SEED, DRAWS = 44, 10000
CONTRASTS = [('C_mask_depth', 'D_box_depth'), ('C_mask_depth', 'B_mask'), ('D_box_depth', 'A_box'),
             ('B_mask', 'A_box'), ('E_det_box', 'A_box'), ('F_det_box_depth', 'D_box_depth')]


def label_of(category):
    check(category in ('car', 'truck', 'bus', 'motorcycle', 'person'), 'Unexpected class')
    return 2 if category == 'person' else 1


def height_bin(h):
    lo = [b for b in BINS if h >= b][-1]
    hi = {0: 50, 50: 100, 100: 200, 200: None}[lo]
    return f'{lo}-{hi}' if hi else f'{lo}+'


def regions(uv, box, mask):
    """Box, mask and centre-core membership. Same geometry as associate44b.select."""
    x, y, r, b = box
    inside = ((uv >= [x, y]) & (uv < [r, b])).all(axis=1)
    u, v = np.floor(uv).astype(int).T
    member = mask[v, u]
    core = (np.abs((uv - [x, y]) / [r - x, b - y] - .5) <= .3).all(axis=1)
    return inside, member, core


def reason(region, core, chosen):
    """Why an arm selected nothing. Empty string when it selected points."""
    if chosen.any():
        return ''
    if not region.any():
        return 'no_points'
    if (region & core).sum() < 3:
        return 'abstain'
    return 'gated_out'


def contours(mask):
    try:
        import cv2
    except ImportError:          # outlines are only for figures; scores do not use them
        return []
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) for c in found if cv2.contourArea(c) >= 4]
    return [c.astype(int).tolist() for c in keep]


def load(root):
    kit = root / 'v57/pilot'
    tasks = json.loads((kit / 'tasks.json').read_bytes())
    seg = json.loads((root / 'v44a/segment/predictions.json').read_bytes())
    det = json.loads((root / 'v44a/detect/predictions.json').read_bytes())
    check(seg['task'] == 'segment' and seg['sha256'] == WEIGHT, 'Unexpected segment model')
    check(det['task'] == 'detect' and det['sha256'] == DET_WEIGHT, 'Unexpected detector')
    check([r['task'] for r in seg['rows']] == tasks and [r['task'] for r in det['rows']] == tasks,
          'Task order or identity changed')
    return kit, tasks, seg['rows'], det['rows']


def selections(root, strict=True):
    """Per-instance point sets for A-D (segmenter) and E-F (detector). Never reads references."""
    kit, tasks, seg, det = load(root)
    by_scan = {}
    for i, t in enumerate(tasks):
        by_scan.setdefault(t['token'], []).append(i)
    if strict:
        check(len(tasks) == 72 and len(by_scan) == 12, 'Expected 72 views and 12 scans')
    for token, idx in by_scan.items():
        check(len(idx) == 6 and {tasks[i]['camera'] for i in idx} == CAMS, 'Camera mismatch')
    objects, views = [], []
    for i, t in enumerate(tasks):
        token, camera = t['token'], t['camera']
        image = (kit / t['image']).resolve()
        check(image.is_relative_to((kit / 'images').resolve()) and sha(image) == t['sha256'], 'Bad image ' + str(i))
        w, h = seg[i]['size']
        check(det[i]['size'] == [w, h], 'Detector size mismatch')
        with np.load(root / 'v57' / token / 'scan.npz') as f:
            n = len(f['points'])
        with np.load(root / 'v57' / token / (camera + '.npz')) as f:
            check(f['size'].tolist() == [w, h], 'Image size mismatch')
            ids, uv, z = f['ids'], f['uv'], f['z']
        validate(ids, uv, z, w, h, n)
        masks = masks_for(root / 'v44a/segment' / f'{i:03}.npz', len(seg[i]['boxes']), h, w)
        blank = np.zeros((h, w), bool)
        local = np.zeros((len(ALL_ARMS), len(ids)), np.uint8)
        for source, boxes in (('segment', seg[i]['boxes']), ('detect', det[i]['boxes'])):
            for j, b in enumerate(boxes):
                cls = label_of(b['category'])
                mask = masks[j] if source == 'segment' else blank
                a, bm, c, d = select(uv, z, b['xyxy'], mask, cls)
                inside, member, core = regions(uv, b['xyxy'], mask)
                check(np.array_equal(inside, a) and np.array_equal(member, bm), 'Geometry drift')
                if source == 'segment':
                    sets = dict(zip(ARMS, (a, bm, c, d)))
                    why = dict(zip(ARMS, (reason(inside, np.ones_like(core), a), reason(member, np.ones_like(core), bm),
                                          reason(member, core, c), reason(inside, core, d))))
                else:
                    sets = dict(zip(DET_ARMS, (a, d)))
                    why = dict(zip(DET_ARMS, (reason(inside, np.ones_like(core), a), reason(inside, core, d))))
                for arm, s in sets.items():
                    local[ALL_ARMS.index(arm), s] |= cls
                x, y, r, bb = b['xyxy']
                objects.append(dict(scan=token, view=i, camera=camera, source=source, instance=j,
                                    category=b['category'], label=LABELS[cls], cls=cls, score=b['score'],
                                    box=[x, y, r, bb], height=bb - y, region=ids[inside],
                                    sets={k: ids[s] for k, s in sets.items()}, reasons=why,
                                    outline=contours(mask) if source == 'segment' else []))
        views.append(dict(index=i, scan=token, camera=camera, image=image, size=[w, h], ids=ids, uv=uv, local=local))
    return objects, views, list(by_scan)


def verify_run(root, run, objects, script):
    """The review must describe the exact association run it extends."""
    with (run / 'objects.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    with np.load(run / 'links.npz') as f:
        ids, off = f['ids'], f['offsets']
    seg = [o for o in objects if o['source'] == 'segment']
    check(len(rows) == len(seg) and len(off) == 4 * len(seg) + 1, 'Run does not match inputs')
    for k, (r, o) in enumerate(zip(rows, seg)):
        check((r['scan'], int(r['view']), int(r['instance']), r['category']) ==
              (o['scan'], o['view'], o['instance'], o['category']), 'Object order mismatch')
        for a, arm in enumerate(ARMS):
            got = ids[off[4 * k + a]:off[4 * k + a + 1]]
            check(np.array_equal(got, o['sets'][arm]) and int(r[arm]) == len(got), 'Selection mismatch ' + arm)
    info = json.loads((run / 'inputs.json').read_bytes())
    check(info['script'] == sha(script), 'Association script changed since the run')
    check(info['predictions'] == sha(root / 'v44a/segment/predictions.json')
          and info['tasks'] == sha(root / 'v57/pilot/tasks.json'), 'Predictions or tasks changed')
    for name, digest in info['files'].items():   # keys are relative to artifacts/, Windows or POSIX
        check(sha(root / Path(name.replace('\\', '/'))) == digest, 'Input changed: ' + name)
    return len(seg)


def box_class(category):
    return 0 if category in EXCLUDED else 1 if category.startswith('vehicle.') else 2


def membership(points, T, annotations):
    """First containing box per point (pre-registered), the same but preferring vehicle and person
    boxes over trailer and bicycle (post hoc sensitivity), each box's point set, OR-ed class flags.
    Same geometry as v5.fusion57.reference; flags must equal its output."""
    from v4.audit import transform
    from v5.odometry import apply
    first = np.full(len(points), -1, np.int64)
    scored = np.full(len(points), -1, np.int64)   # post hoc: first box of a scored class
    flags = np.zeros(len(points), np.uint8)
    hits = np.zeros(len(points), np.int64)
    members = []
    for k, r in enumerate(annotations):
        xyz = apply(np.linalg.solve(transform(r), T), points)
        whl = np.array(r['size'])
        inside = (np.abs(xyz) <= whl[[1, 0, 2]] / 2).all(axis=1)
        hits += inside
        first[inside & (first < 0)] = k
        if box_class(r['category']):
            scored[inside & (scored < 0)] = k
        flags[inside] |= box_class(r['category'])
        members.append(inside)
    scored[scored < 0] = first[scored < 0]
    return first, scored, members, flags, int((hits > 1).sum())


def judge(chosen, first, flags, cls, classes):
    """Instance outcome from its selected scan point IDs."""
    n = len(chosen)
    if n == 0:
        return dict(n=0, matched=0, purity=None, dominant=-1, share=None, outcome='empty')
    matched = int(((flags[chosen] & cls) != 0).sum())
    k = first[chosen]
    k = k[k >= 0]
    if len(k) == 0:
        return dict(n=n, matched=matched, purity=matched / n, dominant=-1, share=0.0, outcome='mixed')
    values, counts = np.unique(k, return_counts=True)
    d = int(values[np.argmax(counts)])
    share = counts.max() / n
    outcome = 'mixed'
    if share >= .5:
        outcome = 'correct' if classes[d] == cls else 'excluded' if classes[d] == 0 else 'wrong_class'
    return dict(n=n, matched=matched, purity=matched / n, dominant=d, share=share, outcome=outcome)


def evidence(region, members, classes, cls):
    """Largest number of region points inside one same-class reference box, and that box."""
    best, box = 0, -1
    for k, m in enumerate(members):
        if classes[k] == cls:
            c = int(m[region].sum())
            if c > best:
                best, box = c, k
    return best, box


def score(root, objects, views, tokens, reference):
    """Point, instance and object scores. Reference boxes are read here only."""
    annotations = json.loads((root / 'v57/reference.json').read_bytes())
    points_rows, inst_rows, obj_rows, multi = [], [], [], 0
    by_view = {v['index']: v for v in views}
    truth_of = {}
    for token in tokens:
        with np.load(root / 'v57' / token / 'scan.npz') as f:
            pts, T = f['points'], f['world']
        ann = annotations[token]
        first, scored, members, flags, m = membership(pts, T, ann)
        check(np.array_equal(flags, reference(pts, T, ann)), 'Reference geometry differs from fusion57')
        multi += m
        classes = [box_class(r['category']) for r in ann]
        names = [r['category'] for r in ann]
        truth_of[token] = flags
        seen = np.zeros(len(pts), bool)
        scan_flags = np.zeros((len(ALL_ARMS), len(pts)), np.uint8)
        for v in views:
            if v['scan'] == token:
                seen[v['ids']] = True
                scan_flags[:, v['ids']] |= v['local']
        mine = [o for o in objects if o['scan'] == token]
        for a, arm in enumerate(ALL_ARMS):
            source = 'detect' if arm in DET_ARMS else 'segment'
            for cls, label in LABELS.items():
                group = [o for o in mine if o['source'] == source and o['cls'] == cls]
                points_rows.append(dict(scan=token, arm=arm, label=label, visible=int(seen.sum()),
                                        conflicts=int((scan_flags[a] == 3).sum()), instances=len(group),
                                        empty=sum(len(o['sets'][arm]) == 0 for o in group),
                                        **count(scan_flags[a], flags, seen, cls)))
        for o in mine:
            ev, ev_box = evidence(o['region'], members, classes, o['cls'])
            for arm, chosen in o['sets'].items():
                j = judge(chosen, first, flags, o['cls'], classes)
                alt = judge(chosen, scored, flags, o['cls'], classes)['outcome']
                inst_rows.append(dict(scan=token, view=o['view'], camera=o['camera'], source=o['source'],
                                      instance=o['instance'], category=o['category'], label=o['label'],
                                      score=round(o['score'], 4), height=round(o['height'], 1),
                                      bin=height_bin(o['height']), arm=arm, n=j['n'], matched=j['matched'],
                                      purity=j['purity'], dominant=j['dominant'],
                                      dominant_category=names[j['dominant']] if j['dominant'] >= 0 else '',
                                      share=j['share'], outcome=j['outcome'], outcome_scored_first=alt,
                                      evidence=ev, evidence_box=ev_box,
                                      reason=o['reasons'][arm]))
        for k, r in enumerate(ann):
            if classes[k] == 0:
                continue
            visible = int((members[k] & seen).sum())
            for arm in ALL_ARMS:
                source = 'detect' if arm in DET_ARMS else 'segment'
                group = [o for o in mine if o['source'] == source and o['cls'] == classes[k]]
                covered = any(int(members[k][o['region']].sum()) >= 3 for o in group)
                linked = any(x['arm'] == arm and x['scan'] == token and x['outcome'] == 'correct'
                             and x['dominant'] == k and x['source'] == source and x['label'] == LABELS[classes[k]]
                             for x in inst_rows)
                obj_rows.append(dict(scan=token, box=k, category=r['category'], label=LABELS[classes[k]],
                                     arm=arm, points=visible, visible=visible >= 3,
                                     covered=covered and visible >= 3, linked=linked and visible >= 3))
    return points_rows, inst_rows, obj_rows, multi, truth_of


def totals(points_rows):
    out = []
    for label in LABELS.values():
        for arm in ALL_ARMS:
            sub = [r for r in points_rows if r['arm'] == arm and r['label'] == label]
            sums = {k: sum(r[k] for r in sub) for k in ('visible', 'conflicts', 'instances', 'empty')}
            out.append(dict(label=label, arm=arm, **sums,
                            **stats(*(sum(r[k] for r in sub) for k in ('selected', 'reference', 'matched')))))
    return out


def summarize(inst_rows, obj_rows):
    inst, empty, objs = [], [], []
    for label in LABELS.values():
        for arm in ALL_ARMS:
            rows = [r for r in inst_rows if r['arm'] == arm and r['label'] == label]
            groups = [('all', rows), ('evidence', [r for r in rows if r['evidence'] >= 3]),
                      ('no_evidence', [r for r in rows if r['evidence'] < 3])]
            groups += [('height ' + b, [r for r in rows if r['bin'] == b])
                       for b in ('0-50', '50-100', '100-200', '200+')]
            for name, g in groups:
                pur = [r['purity'] for r in g if r['purity'] is not None]
                inst.append(dict(label=label, arm=arm, group=name, instances=len(g),
                                 **{k: sum(r['outcome'] == k for r in g) for k in OUTCOMES},
                                 correct_rate=sum(r['outcome'] == 'correct' for r in g) / len(g) if g else None,
                                 correct_scored_first=sum(r['outcome_scored_first'] == 'correct' for r in g),
                                 mean_purity=float(np.mean(pur)) if pur else None))
            for b in ('all', '0-50', '50-100', '100-200', '200+'):
                g = [r for r in rows if r['outcome'] == 'empty' and (b == 'all' or r['bin'] == b)]
                empty.append(dict(label=label, arm=arm, height=b, empty=len(g),
                                  empty_with_evidence=sum(r['evidence'] >= 3 for r in g),
                                  **{k: sum(r['reason'] == k for r in g) for k in ('no_points', 'abstain', 'gated_out')}))
            orows = [r for r in obj_rows if r['arm'] == arm and r['label'] == label]
            objs.append(dict(label=label, arm=arm, boxes=len(orows), visible=sum(r['visible'] for r in orows),
                             covered=sum(r['covered'] for r in orows), linked=sum(r['linked'] for r in orows)))
    return inst, empty, objs


def per_scan(tokens, points_rows, inst_rows, obj_rows, label='vehicle'):
    """Per-scan sums used by the cluster bootstrap."""
    P = {arm: np.array([[sum(r[k] for r in points_rows if r['scan'] == t and r['arm'] == arm and r['label'] == label)
                         for k in ('selected', 'reference', 'matched')] for t in tokens], float) for arm in ALL_ARMS}
    I = {arm: np.array([[sum(r['outcome'] == 'correct' for r in inst_rows if r['scan'] == t and r['arm'] == arm
                             and r['label'] == label and r['evidence'] >= 3),
                         sum(1 for r in inst_rows if r['scan'] == t and r['arm'] == arm and r['label'] == label
                             and r['evidence'] >= 3)] for t in tokens], float) for arm in ALL_ARMS}
    O = {arm: np.array([[sum(r['linked'] for r in obj_rows if r['scan'] == t and r['arm'] == arm and r['label'] == label),
                         sum(r['visible'] for r in obj_rows if r['scan'] == t and r['arm'] == arm and r['label'] == label)]
                        for t in tokens], float) for arm in ALL_ARMS}
    return P, I, O


def f1(x):
    return 2 * x[..., 2] / (x[..., 0] + x[..., 1])


def rate(x):
    return x[..., 0] / x[..., 1]


def bootstrap(P, I, O, seed=SEED, draws=DRAWS):
    """Whole-scan resampling. Percentile 95% intervals for paired differences."""
    k = len(next(iter(P.values())))
    pick = np.random.default_rng(seed).integers(0, k, size=(draws, k))
    out = []
    def add(metric, a, b, table, fn):
        point = float(fn(table[a].sum(0)) - fn(table[b].sum(0)))
        sims = fn(table[a][pick].sum(1)) - fn(table[b][pick].sum(1))
        lo, hi = np.nanpercentile(sims, [2.5, 97.5])
        wins = int(np.sum(fn(table[a]) > fn(table[b]))) if metric == 'vehicle point F1' else None
        out.append(dict(metric=metric, contrast=f'{a} minus {b}', estimate=point, lo=float(lo), hi=float(hi),
                        scan_wins=wins, scans=k, draws=draws, seed=seed))
    for a, b in CONTRASTS:
        add('vehicle point F1', a, b, P, f1)
    add('vehicle evidence-backed instance correct rate', 'C_mask_depth', 'D_box_depth', I, rate)
    add('vehicle object association rate', 'C_mask_depth', 'D_box_depth', O, rate)
    return out


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:   # LF endings on every platform
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


# ----- figures -----------------------------------------------------------------------------------

COL = dict(tp=(80, 200, 60), fp=(60, 60, 235), fn=(0, 190, 255), bg=(200, 200, 200), conflict=(200, 80, 255))


def statuses(ids, chosen, region, truth, cls):
    """tp/fp for chosen points, fn for same-class reference points inside the box but not chosen."""
    sel = np.isin(ids, chosen)
    ref = (truth[ids] & cls) != 0
    box = np.isin(ids, region)
    return sel & ref, sel & ~ref, ~sel & ref & box


def panel(view, obj, arm, truth, title):
    import cv2
    img = cv2.imread(str(view['image']))
    x, y, r, b = obj['box']
    mx, my = max(.25 * (r - x), 30), max(.25 * (b - y), 30)
    X0, Y0 = int(max(0, x - mx)), int(max(0, y - my))
    X1, Y1 = int(min(img.shape[1], r + mx)), int(min(img.shape[0], b + my))
    s = 300 / (Y1 - Y0)
    if (X1 - X0) * s > 560:
        s = 560 / (X1 - X0)
    crop = cv2.resize(img[Y0:Y1, X0:X1], (max(1, int((X1 - X0) * s)), max(1, int((Y1 - Y0) * s))),
                      interpolation=cv2.INTER_AREA)
    uv = (view['uv'] - [X0, Y0]) * s
    keep = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < crop.shape[1]) & (uv[:, 1] < crop.shape[0])
    tp, fp, fn = statuses(view['ids'], obj['sets'][arm], obj['region'], truth, obj['cls'])
    for p in uv[keep & ~(tp | fp | fn)]:
        cv2.circle(crop, (int(p[0]), int(p[1])), 1, COL['bg'], -1, cv2.LINE_AA)
    for c in obj['outline']:
        cv2.polylines(crop, [((np.array(c) - [X0, Y0]) * s).astype(np.int32)], True, (255, 230, 0), 2, cv2.LINE_AA)
    cv2.rectangle(crop, (int((x - X0) * s), int((y - Y0) * s)), (int((r - X0) * s), int((b - Y0) * s)),
                  (255, 255, 255), 1, cv2.LINE_AA)
    for mask, col in ((fn, COL['fn']), (fp, COL['fp']), (tp, COL['tp'])):
        for p in uv[keep & mask]:
            cv2.circle(crop, (int(p[0]), int(p[1])), 3, col, -1, cv2.LINE_AA)
    head = np.full((44, max(crop.shape[1], 420), 3), 24, np.uint8)
    for k, line in enumerate(title):
        cv2.putText(head, line, (6, 17 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
    body = np.full((crop.shape[0], head.shape[1], 3), 24, np.uint8)
    body[:, :crop.shape[1]] = crop
    return np.vstack([head, body])


def sheet(panels, name, caption):
    import cv2
    if not panels:
        panels = [np.full((80, 420, 3), 24, np.uint8)]
    w = max(p.shape[1] for p in panels)
    rows = []
    for i in range(0, len(panels), 2):
        pair = [np.pad(p, ((0, 0), (0, w - p.shape[1]), (0, 0)), constant_values=24) for p in panels[i:i + 2]]
        h = max(p.shape[0] for p in pair)
        pair = [np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0)), constant_values=24) for p in pair]
        if len(pair) == 1:
            pair.append(np.full_like(pair[0], 24))
        rows.append(np.hstack([pair[0], np.full((h, 8, 3), 24, np.uint8), pair[1]]))
    out = np.vstack([np.vstack([r, np.full((8, r.shape[1], 3), 24, np.uint8)]) for r in rows])
    foot = np.full((30, out.shape[1], 3), 24, np.uint8)
    cv2.putText(foot, caption, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(name), np.vstack([out, foot]))


def overview(view, objs, truth, name, arm='C_mask_depth'):
    import cv2
    img = cv2.imread(str(view['image']))
    a = ALL_ARMS.index(arm)
    code = view['local'][a]
    ref = truth[view['ids']]
    for p in view['uv'][(code == 0) & (ref == 0)]:
        cv2.circle(img, (int(p[0]), int(p[1])), 1, COL['bg'], -1, cv2.LINE_AA)
    for o in objs:
        col = (255, 230, 0) if o['cls'] == 1 else (255, 80, 255)
        for c in o['outline']:
            cv2.polylines(img, [np.array(c, np.int32)], True, col, 2, cv2.LINE_AA)
    groups = [((code == 0) & (ref != 0), COL['fn']), ((code == 3), COL['conflict']),
              ((code > 0) & (code < 3) & ((ref & code) == 0), COL['fp']), ((code > 0) & (code < 3) & ((ref & code) != 0), COL['tp'])]
    for mask, col in groups:
        for p in view['uv'][mask]:
            cv2.circle(img, (int(p[0]), int(p[1])), 3, col, -1, cv2.LINE_AA)
    img = cv2.resize(img, (1200, int(img.shape[0] * 1200 / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.putText(img, f'{view["camera"]}  arm {arm}  green TP  red FP  amber FN (any reference point not chosen)  '
                f'cyan vehicle mask  magenta person mask', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(name), img)


def gallery(out, objects, views, inst_rows, truth_of):
    by_view = {v['index']: v for v in views}
    key = {(r['view'], r['source'], r['instance'], r['arm']): r for r in inst_rows}
    obj = {(o['view'], o['source'], o['instance']): o for o in objects}
    def rows(arm, label, keep, order):
        g = [r for r in inst_rows if r['arm'] == arm and r['label'] == label and r['source'] == 'segment' and keep(r)]
        return sorted(g, key=order)[:4]
    picks = {
        'G1': ('C_mask_depth', rows('C_mask_depth', 'vehicle', lambda r: r['outcome'] == 'empty' and r['evidence'] >= 3,
                                    lambda r: (-r['evidence'], r['view'], r['instance']))),
        'G2': ('B_mask', rows('B_mask', 'vehicle', lambda r: r['n'] > 0,
                              lambda r: (-(r['n'] - r['matched']), r['view'], r['instance']))),
        'G3': ('C_mask_depth', rows('C_mask_depth', 'vehicle', lambda r: r['outcome'] not in ('empty', 'correct'),
                                    lambda r: (-r['n'], r['view'], r['instance'])) +
               rows('C_mask_depth', 'person', lambda r: r['outcome'] not in ('empty', 'correct'),
                    lambda r: (-r['n'], r['view'], r['instance']))),
        'G4': ('D_box_depth', rows('D_box_depth', 'person', lambda r: r['outcome'] != 'correct',
                                   lambda r: (-r['n'], r['view'], r['instance']))),
    }
    picks['G3'] = ('C_mask_depth', sorted(picks['G3'][1], key=lambda r: (-r['n'], r['view'], r['instance']))[:4])
    captions = dict(G1='G1 vehicle, C empty although its box holds >=3 points of one vehicle box',
                    G2='G2 vehicle, B mask: largest number of points outside vehicle boxes',
                    G3='G3 C non-empty but not correct',
                    G4='G4 person, D not correct')
    listing = []
    for g, (arm, chosen) in picks.items():
        panels = []
        for r in chosen:
            o = obj[(r['view'], 'segment', r['instance'])]
            pur = '-' if r['purity'] is None else f"{r['purity']:.2f}"
            title = [f"{g} view {r['view']} {r['camera']} {r['category']} {arm} n={r['n']} purity={pur} {r['outcome']}",
                     f"evidence={r['evidence']} height={r['height']:.0f}px reason={r['reason'] or '-'} "
                     f"dominant={r['dominant_category'] or '-'}"]
            panels.append(panel(by_view[r['view']], o, arm, truth_of[r['scan']], title))
            listing.append(dict(group=g, arm=arm, view=r['view'], camera=r['camera'], instance=r['instance'],
                                category=r['category'], n=r['n'], purity=r['purity'], outcome=r['outcome'],
                                evidence=r['evidence'], height=r['height'], reason=r['reason'],
                                dominant_category=r['dominant_category']))
        sheet(panels, out / f'{g}.png', captions[g] + '. green TP, red FP, amber reference point in box not chosen, cyan mask')
    seg = [o for o in objects if o['source'] == 'segment']
    for label, cls in (('vehicle', 1), ('person', 2)):
        tally = {}
        for o in seg:
            if o['cls'] == cls:
                tally[o['view']] = tally.get(o['view'], 0) + 1
        v = sorted(tally, key=lambda k: (-tally[k], k))[0]
        overview(by_view[v], [o for o in seg if o['view'] == v], truth_of[by_view[v]['scan']], out / f'overview_{label}.png')
        listing.append(dict(group='overview_' + label, arm='C_mask_depth', view=v, camera=by_view[v]['camera'],
                            instance='', category='', n='', purity='', outcome='', evidence='', height='',
                            reason='', dominant_category=''))
    return listing


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>V4.4b 复核 · 误选与漏选</title>
<style>body{background:#101923;color:#eef3f8;font:15px system-ui;margin:2% auto;width:94%;max-width:1500px}
button,select{background:#213244;color:#fff;padding:7px;border:1px solid #607485;border-radius:6px}
#wrap{position:relative}img,canvas{width:100%;display:block}canvas{position:absolute;inset:0}
.k{display:inline-block;width:10px;height:10px;border-radius:5px;margin:0 4px 0 12px}</style>
<h2>V4.4b 复核：掩码轮廓、误选与漏选</h2>
<button id="prev">←</button> <select id="pick"></select> <button id="next">→</button>
<select id="arm"><option>A 分割框</option><option>B 掩码</option><option>C 掩码＋深度</option><option>D 分割框＋深度</option><option>E 检测框</option><option>F 检测框＋深度</option></select>
<label><input id="bg" type="checkbox">背景点</label> <label><input id="ol" type="checkbox" checked>掩码轮廓</label>
<p id="info"></p><div id="wrap"><img id="photo" alt="相机原图"><canvas id="c"></canvas></div>
<p><span class="k" style="background:#3cc850"></span>选中且在同类参考框内 <span class="k" style="background:#eb3c3c"></span>选中但不在同类参考框内（误选）
<span class="k" style="background:#ffbe00"></span>参考框内点未被本视角选中（漏选，含检测器漏检目标） <span class="k" style="background:#ff50c8"></span>类别冲突
<br>单视角显示；点级统计按扫描去重。参考只用于评分和本页着色，关联时未读入。</p>
<script>
const V=/*DATA*/,el=id=>document.getElementById(id),pick=el('pick')
V.forEach((d,i)=>pick.add(new Option((i+1)+' / '+V.length+' · '+d.camera+' · 分割 '+d.seg.length+' · 检测 '+d.det.length,i)))
function render(dt=0){pick.selectedIndex=(pick.selectedIndex+dt+V.length)%V.length
const v=V[pick.selectedIndex],a=el('arm').selectedIndex,c=el('c'),g=c.getContext('2d'),s=v.codes[a]
c.width=v.size[0];c.height=v.size[1];el('photo').src=v.image
const boxes=a>=4?v.det:v.seg;g.lineWidth=2
for(const b of boxes){g.strokeStyle=b.p?'#ff50ff':'#ffffff';g.strokeRect(b.x[0],b.x[1],b.x[2]-b.x[0],b.x[3]-b.x[1])
if(a<4&&el('ol').checked)for(const o of b.o){g.strokeStyle=b.p?'#ff50ff':'#00e6ff';g.beginPath();o.forEach((q,k)=>k?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1]));g.closePath();g.stroke()}}
const n={tp:0,fp:0,fn:0,cf:0}
s.forEach((k,i)=>{const r=v.ref[i];let col=null,rad=3
if(k==3){col='#ff50c8';n.cf++}else if(k){if(r&k){col='#3cc850';n.tp++}else{col='#eb3c3c';n.fp++}}
else if(r){col='#ffbe00';n.fn++}else if(el('bg').checked){col='#c8c8c877';rad=1.2}
if(!col)return;const [x,y]=v.uv[i];g.fillStyle=col;g.beginPath();g.arc(x,y,rad,0,7);g.fill()})
el('info').textContent='扫描 '+(v.scan+1)+' · 投影点 '+s.length+' · 选中且命中 '+n.tp+' · 误选 '+n.fp+' · 漏选 '+n.fn+' · 冲突 '+n.cf}
el('prev').onclick=()=>render(-1);el('next').onclick=()=>render(1)
for(const k of ['arm','pick','bg','ol'])el(k).onchange=()=>render()
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))render(e.key==='ArrowLeft'?-1:1)}
render()</script></html>"""


def page(out, objects, views, tokens, truth_of):
    data = []
    for v in views:
        mine = [o for o in objects if o['view'] == v['index']]
        data.append(dict(scan=tokens.index(v['scan']), camera=v['camera'], size=v['size'],
                         image=os.path.relpath(v['image'], out).replace('\\', '/'),
                         seg=[dict(x=[round(c, 1) for c in o['box']], p=o['cls'] == 2, o=o['outline'])
                              for o in mine if o['source'] == 'segment'],
                         det=[dict(x=[round(c, 1) for c in o['box']], p=o['cls'] == 2, o=[])
                              for o in mine if o['source'] == 'detect'],
                         uv=v['uv'].round(1).tolist(), ref=truth_of[v['scan']][v['ids']].tolist(),
                         codes=v['local'].tolist()))
    (out / 'review44b.html').write_text(PAGE.replace('/*DATA*/', json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')),
                                        encoding='utf8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True, help='artifacts/v44b/run_* written by v4.associate44b')
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--results', type=Path, default=Path('results'))
    args = p.parse_args()
    repo = args.repo.resolve()
    root = repo / 'artifacts'
    run = args.run if args.run.is_absolute() else repo / args.run
    os.chdir(repo)
    objects, views, tokens = selections(root)
    n = verify_run(root, run, objects, repo / 'v4/associate44b.py')
    print('Selections fixed and match', run.name, '·', n, 'segment instances ·',
          sum(o['source'] == 'detect' for o in objects), 'detector instances', flush=True)
    from v5.fusion57 import reference
    points_rows, inst_rows, obj_rows, multi, truth_of = score(root, objects, views, tokens, reference)
    with (run / 'totals.csv').open(encoding='utf-8-sig') as f:
        old = list(csv.DictReader(f))
    mine = totals(points_rows)
    for r in old:
        m = next(x for x in mine if x['label'] == r['label'] and x['arm'] == r['arm'])
        check(all(int(r[k]) == m[k] for k in ('selected', 'reference', 'matched', 'empty', 'conflicts')),
              'Point totals differ from the run')
    inst, empty, objs = summarize(inst_rows, obj_rows)
    P, I, O = per_scan(tokens, points_rows, inst_rows, obj_rows)
    boot = bootstrap(P, I, O)
    res = args.results if args.results.is_absolute() else repo / args.results
    write(res / 'v44b_points.csv', mine)
    write(res / 'v44b_scans.csv', points_rows)
    write(res / 'v44b_instances.csv', inst_rows)
    write(res / 'v44b_instance_summary.csv', inst)
    write(res / 'v44b_empty.csv', empty)
    write(res / 'v44b_objects.csv', objs)
    out = root / 'v44b' / ('review_' + run.name)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import cv2  # noqa: F401
        listing = gallery(out, objects, views, inst_rows, truth_of)
        write(res / 'v44b_failures.csv', listing)
    except ImportError:
        print('opencv-python not installed: skipped PNG failure sheets and mask outlines', flush=True)
    page(out, objects, views, tokens, truth_of)
    summary = dict(run=run.name, review_script=sha(Path(__file__)), association_script=sha(repo / 'v4/associate44b.py'),
                   detector_sha256=DET_WEIGHT, segmenter_sha256=WEIGHT, reference_sha256=sha(root / 'v57/reference.json'),
                   checks=dict(selections_match_links=True, point_totals_match_run=True,
                               reference_geometry_matches_fusion57=True, points_in_several_boxes=multi),
                   bootstrap=boot)
    (res / 'v44b_review.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf8',
                                          newline='\n')
    for r in mine:
        print(r['label'], r['arm'], 'P/R/F1', *[round(r[k], 4) if r[k] is not None else '-' for k in ('precision', 'recall', 'f1')],
              'empty', r['empty'], 'conflicts', r['conflicts'])
    for r in boot:
        print(r['metric'], r['contrast'], round(r['estimate'], 4), [round(r['lo'], 4), round(r['hi'], 4)])
    print('Figures and page:', out)


if __name__ == '__main__':
    main()
