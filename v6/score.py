"""Thresholds from the development scenes, then the decisions on the two test sets (v6/plan.md 5 to 8).

    python -m v6.score dev      # results/v6_dev.csv, then the thresholds of B and C in results/v6_freeze.json
    python -m v6.score test     # results/v6_test.json with the decisions, v6_scenes.csv, v6_curve.csv

Annotated vehicles, region and matching are the functions of V5.8 (v5/eval58.py), and the merging of cameras that of
V4.5 (v4/lead45.py). Nothing here reads part 05 or part 10 before results/v6_freeze.json exists.
"""
import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v6.detect import ARMS, LOW, SEEDS, SETS, SPLITS, found, sha, views

THRESHOLDS = tuple(round(LOW + .05*k, 2) for k in range(11))       # 0.10 to 0.60
FIXED = .25                                                        # arm A, as since V4.4a
B = tuple(f'B{s}' for s in SEEDS)
DRAWS, SEED = 10000, 60
# name: light, measure, what the lower end of the 95% interval of B - A has to exceed
RULES = dict(N=('night', 'recall', .05), G1=('night', 'precision', -.03), G2=('day', 'recall', -.02),
             G3=('day', 'precision', -.03))
CLOSE = .03                                                        # C this close to B at night has to be reported
EVENING = '2018-11-14'                                             # the development night scenes
COUNTS = ('gt', 'tp', 'fp', 'gt_near', 'tp_near', 'gt_far', 'tp_far')
FREEZE, RESULTS = Path('results/v6_freeze.json'), Path('results')
CODE = ('v6/plan.md', 'v6/detect.py', 'v6/score.py', 'v4/audit.py', 'v4/associate44b.py', 'v4/distance44c.py',
        'v4/distance44c2.py', 'v4/frames45.py', 'v4/lead45.py', 'v5/eval58.py', 'v5/prepare58.py', 'v5/prepare59.py',
        'v5/project57.py', 'v5/track58.py')


# ---------- data ----------

class Data:
    """Keyframes, ego poses and annotated vehicles of a split."""

    def __init__(self, names):
        from v4.frames45 import Calibration
        from v4.lead45 import ego_track
        from v5.eval58 import gt_sets, manifest_rows
        from v5.prepare58 import log_of
        self.order, self.ego, self.ann, self.part, self.log, self.light = {}, {}, {}, {}, {}, {}
        self.cal = {}
        for name in names:
            base, _, annotations = map(Path, SETS[name])
            self.cal[name] = Calibration(base)
            rows, boxes = manifest_rows(base, set(views(name))), json.loads(annotations.read_bytes())
            night = {s['name'] for s in json.loads((base/'meta/scene.json').read_bytes())
                     if 'night' in s['description'].lower()}
            self.ego.update(ego_track(self.cal[name], rows))
            for r in rows:
                scene, token = r['scene'], r['sample_token']
                self.order.setdefault(scene, []).append(token)
                self.ann[token] = boxes[token]['annotations']
                self.part[scene], self.log[scene] = name, log_of(r['files']['CAM_FRONT'])
                self.light[scene] = 'night' if scene in night else 'day'
        self.truth = {t: gt_sets(self, t) for t in self.ego}

    def scenes(self, light):
        return [s for s in self.order if self.light[s] == light]

    @lru_cache(maxsize=None)
    def detections(self, arm, scene):
        return json.loads(found(arm, self.part[scene], scene).read_bytes())

    def vehicles(self, arm, scene, threshold):
        """{token: vehicles}: what this arm reports above the threshold, one entry per vehicle over the cameras."""
        from v4.lead45 import merge
        return {t: merge([v for v in rows if v['score'] > threshold and v['n']])
                for t, rows in self.detections(arm, scene).items()}


def count(data, scene, vehicles):
    from v5.eval58 import in_region, match_frame, range_bin
    c = dict.fromkeys(COUNTS, 0)
    for t in data.order[scene]:
        pose, (valid, ignore) = data.ego[t], data.truth[t]
        seen = [v for v in vehicles[t] if in_region(v['xy'], pose)]
        pairs, wrong = match_frame(seen, valid, ignore)
        c['gt'], c['tp'], c['fp'] = c['gt'] + len(valid), c['tp'] + len(pairs), c['fp'] + len(wrong)
        for _, p in valid:
            c[f'gt_{range_bin(p, pose)}'] += 1
        for _, j, _ in pairs:
            c[f'tp_{range_bin(valid[j][1], pose)}'] += 1
    return c


def table(data, arm, threshold):
    """{scene: counts} of one arm at one threshold."""
    return {scene: count(data, scene, data.vehicles(arm, scene, threshold)) for scene in data.order}


def total(counts, scenes):
    return {k: sum(counts[s][k] for s in scenes) for k in COUNTS}


def recall(c):
    return c['tp']/max(c['gt'], 1)


def precision(c):
    return c['tp']/max(c['tp'] + c['fp'], 1)


def unchanged(data):
    """Arm A at its threshold against the vehicles that V4.5, V5.8 and V5.9 stored: keyframes compared and differing."""
    compared = different = 0
    for name in dict.fromkeys(data.part.values()):
        file = Path(SETS[name][1])/'objects_vehicles.json'
        if not file.exists():
            continue
        before = json.loads(file.read_bytes())
        for scene in (s for s in data.order if data.part[s] == name):
            for t, now in data.vehicles('A', scene, FIXED).items():
                compared += 1
                p, q = (np.array(sorted(v['xy'] for v in rows)).reshape(-1, 2) for rows in (now, before[t]))
                different += p.shape != q.shape or bool(len(p) and np.abs(p - q).max() > .001)
    print(f'Arm A against the stored vehicles: {different} of {compared} keyframes differ', flush=True)
    if different > .01*compared:
        raise SystemExit('Arm A is not the perception of the earlier rounds')
    return dict(keyframes=compared, different=different)


def write(name, rows):
    with (RESULTS/name).open('w', newline='', encoding='utf8') as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def curve(data, split):
    """Counts, recall and precision of every arm at every threshold, by day and by night."""
    rows = []
    for arm in ARMS:
        for threshold in THRESHOLDS:
            counts = table(data, arm, threshold)
            for light in ('day', 'night'):
                c = total(counts, data.scenes(light))
                rows.append(dict(split=split, arm=arm, threshold=threshold, light=light, gt=c['gt'], tp=c['tp'],
                                 fp=c['fp'], recall=round(recall(c), 5), precision=round(precision(c), 5)))
        print('  ', arm, 'done', flush=True)
    return rows


# ---------- development ----------

def choose(rows, arms):
    """The lowest threshold with a mean precision by day and by night not below A's; if there is none, the one whose
    smaller difference to A is largest."""
    value = {(r['arm'], r['threshold'], r['light']): r['tp']/max(r['tp'] + r['fp'], 1) for r in rows}
    margin = {t: min(np.mean([value[a, t, light] for a in arms]) - value['A', FIXED, light]
                     for light in ('day', 'night')) for t in THRESHOLDS}
    enough = [t for t in THRESHOLDS if margin[t] >= 0]
    best = enough[0] if enough else max(THRESHOLDS, key=lambda t: margin[t])
    return dict(threshold=best, margin=round(float(margin[best]), 5), rule_met=bool(enough))


def text(path):
    """Fingerprint of a text file, the same with Windows and Linux line ends."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def state():
    root = Path(__file__).resolve().parent.parent
    return dict(code={f: text(root/f) for f in CODE}, weights={arm: sha(ARMS[arm][0]) for arm in ARMS})


def dev():
    if FREEZE.exists():                         # so that a stopped chain of commands can simply be started again
        print(f'{FREEZE} exists, the thresholds are chosen once and stay:', verify())
        return
    data = Data(SPLITS['dev'])
    same = unchanged(data)
    rows = curve(data, 'dev')
    write('v6_dev.csv', rows)
    chosen = dict(A=dict(threshold=FIXED), B=choose(rows, B), C=choose(rows, ('C',)))
    FREEZE.write_text(json.dumps(dict(chosen=chosen, same_as_before=same, **state()), indent=2) + '\n',
                      encoding='utf8', newline='\n')
    print(json.dumps(chosen, indent=2))


def verify():
    if not FREEZE.exists():
        raise SystemExit(f'{FREEZE} is missing: run python -m v6.score dev first')
    frozen, now = json.loads(FREEZE.read_bytes()), state()
    for part in now:
        changed = [k for k in now[part] if frozen[part].get(k) != now[part][k]]
        if changed:
            raise SystemExit('Changed after the thresholds were fixed: ' + ', '.join(changed))
    return {arm: frozen['chosen'][arm[0]]['threshold'] for arm in ARMS}


# ---------- test ----------

def interval(counts, first, second, scenes, measure, draws=DRAWS):
    """Mean of the first arms minus mean of the second arms, with its 95% interval over resampled whole scenes."""
    C = np.array([[[counts[a][s][k] for k in ('gt', 'tp', 'fp')] for s in scenes] for a in (*first, *second)], float)
    pick = np.random.default_rng(SEED).integers(0, len(scenes), (draws, len(scenes)))

    def value(S):                               # arms x ... x counts
        below = S[..., 0] if measure == 'recall' else S[..., 1] + S[..., 2]
        rate = S[..., 1]/np.maximum(below, 1)
        return rate[:len(first)].mean(0) - (rate[len(first):].mean(0) if second else 0)

    lo, hi = np.percentile(value(C[:, pick].sum(2)), [2.5, 97.5])
    return dict(value=round(float(value(C.sum(1))), 5), low=round(float(lo), 5), high=round(float(hi), 5))


def decide(counts, data):
    out = {}
    for name, (light, measure, limit) in RULES.items():
        d = interval(counts, B, ('A',), data.scenes(light), measure)
        out[name] = dict(light=light, measure=measure, limit=limit, **d, holds=d['low'] > limit)
    return out


def conclusion(decisions, night):
    """The wording that v6/plan.md 7 fixed beforehand."""
    if not decisions['N']['holds']:
        said = 'No evidence that fine-tuning brings the gain asked for at night.'
    elif all(d['holds'] for d in decisions.values()):
        said = 'All four rules hold: the fine-tuned model may replace the present one.'
    else:
        said = 'More vehicles are found at night, but at a cost: the present model is not replaced.'
    if night['C'] > night['B'] - CLOSE:
        said += ' Without any training, the higher resolution does about as well at night.'
    return said


def boxes(data, arm, scene, threshold):
    """Annotated vehicles whose centre lies in a vehicle box of one of the images, and those of them found."""
    from v5.eval58 import in_region, match_frame
    cal, inside, both, tp = data.cal[data.part[scene]], 0, 0, 0
    merged = data.vehicles(arm, scene, threshold)
    for t in data.order[scene]:
        valid, ignore = data.truth[t]
        if not valid:
            continue
        seen = [v for v in merged[t] if in_region(v['xy'], data.ego[t])]
        hits = {j for _, j, _ in match_frame(seen, valid, ignore)[0]}
        centre = {a['instance']: a['translation'] for a in data.ann[t]}
        P = np.array([[*centre[i], 1.] for i, _ in valid])
        covered = np.zeros(len(valid), bool)
        for camera, row in cal.rows(t).items():
            found_here = [v['box'] for v in data.detections(arm, scene)[t]
                          if v['camera'] == camera and v['score'] > threshold]
            if not found_here:
                continue
            local = P @ np.linalg.inv(cal.world(row)).T
            K = np.array(cal.cal[row['calibrated_sensor_token']]['camera_intrinsic'])
            uv = local[:, :3] @ K.T
            uv = uv[:, :2]/np.maximum(uv[:, 2:], 1e-6)
            for x1, y1, x2, y2 in found_here:
                covered |= (local[:, 2] > 0) & (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
        inside, tp = inside + int(covered.sum()), tp + len(hits)
        both += sum(bool(covered[j]) for j in hits)
    return np.array([inside, both, tp])


def leads(data, arm, scenes, threshold, windows):
    """F1 of the vehicle in front, by the V4.5 rule that V5.8 also scored."""
    from v5.eval58 import lead_columns, lead_quality, windows_for
    objects = {t: [v['xy'] for v in rows] for s in scenes for t, rows in data.vehicles(arm, s, threshold).items()}
    split = SimpleNamespace(order={s: data.order[s] for s in scenes}, ego=data.ego, objects=objects)
    chosen, history = windows_for(split, windows)
    quality = lead_quality(lead_columns(split, windows, chosen, history, 'B'), windows['X'][chosen])[0]
    return dict(windows=len(chosen), **{k: quality[k] for k in ('gt_lead', 'perceived', 'matched', 'f1')})


def describe(data, counts, thresholds):
    """Everything that v6/plan.md 8 lists beside the decisions."""
    out = {}
    for light in ('day', 'night'):
        scenes, out[light] = data.scenes(light), {}
        for arm in ARMS:
            c = total(counts[arm], scenes)
            inside, both, tp = sum(boxes(data, arm, s, thresholds[arm]) for s in scenes)
            missed = c['gt'] - tp
            out[light][arm] = dict(
                recall=interval(counts, (arm,), (), scenes, 'recall'),
                precision=interval(counts, (arm,), (), scenes, 'precision'), **c,
                recall_near=c['tp_near']/max(c['gt_near'], 1), recall_far=c['tp_far']/max(c['gt_far'], 1),
                box=inside/max(c['gt'], 1), found_with_box=both/max(inside, 1),
                missed_without_box=(missed - (inside - both))/max(missed, 1))
        out[light]['B'] = {m: interval(counts, B, (), scenes, m) for m in ('recall', 'precision')}   # mean of the seeds
    night = data.scenes('night')
    for measure in ('recall', 'precision'):
        for light in ('day', 'night'):
            out[light][f'C - A {measure}'] = interval(counts, ('C',), ('A',), data.scenes(light), measure)
            out[light][f'C - B {measure}'] = interval(counts, ('C',), B, data.scenes(light), measure)
    other = [s for s in night if EVENING not in data.log[s]]
    out['other_evening'] = dict(scenes=len(other), **{
        f'{name} {measure}': interval(counts, first, second, other, measure) for measure in ('recall', 'precision')
        for name, first, second in (('A', ('A',), ()), ('B', B, ()), ('C', ('C',), ()), ('B - A', B, ('A',)))})
    file = Path('artifacts/v45/windows.npz')
    if file.exists():
        with np.load(file) as f:
            windows = dict(f)
        out['lead_night'] = {arm: leads(data, arm, night, thresholds[arm], windows) for arm in ARMS}
    return out


def test():
    thresholds = verify()
    data = Data(SPLITS['test'])
    same = unchanged(data)
    counts = {arm: table(data, arm, thresholds[arm]) for arm in ARMS}
    decisions = decide(counts, data)
    night = {k: np.mean([recall(total(counts[a], data.scenes('night'))) for a in arms])
             for k, arms in dict(A=('A',), B=B, C=('C',)).items()}
    said = conclusion(decisions, night)
    result = dict(thresholds=thresholds, scenes={k: len(data.scenes(k)) for k in ('day', 'night')},
                  same_as_before=same, decisions=decisions, conclusion=said, **describe(data, counts, thresholds))
    (RESULTS/'v6_test.json').write_text(json.dumps(result, indent=2, default=float) + '\n', encoding='utf8',
                                        newline='\n')
    write('v6_scenes.csv', [dict(scene=s, light=data.light[s], log=data.log[s], arm=a, threshold=thresholds[a],
                                 **counts[a][s]) for a in ARMS for s in data.order])
    for light in ('night', 'day'):
        for arm in (*ARMS, 'B'):
            r = result[light][arm]
            print(f'{light:5} {arm:3} above {thresholds[arm if arm in ARMS else B[0]]:.2f}: '
                  f'recall {100*r["recall"]["value"]:5.1f}%, precision {100*r["precision"]["value"]:5.1f}%')
    for name, d in decisions.items():
        print(f'{name:2} {d["light"]:5} {d["measure"]:9} B - A {100*d["value"]:+.1f} points '
              f'[{100*d["low"]:+.1f}, {100*d["high"]:+.1f}], needed > {100*d["limit"]:+.0f}: '
              f'{"holds" if d["holds"] else "DOES NOT HOLD"}')
    print(said, flush=True)
    write('v6_curve.csv', curve(data, 'test'))


if __name__ == '__main__':
    if sys.argv[1:] not in (['dev'], ['test']):
        raise SystemExit(__doc__)
    dict(dev=dev, test=test)[sys.argv[1]]()
