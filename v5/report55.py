"""Score saved candidates, keeping query and pair denominators separate."""
import csv
import json
from collections import defaultdict
import numpy as np
from v4.audit import transform
from v5.report54 import evaluate, stats
from v5.retrieve55 import DEST, OUT, allocate, eligible, key


def choose(group):
    passing = [r for r in group if r.get('accepted')]
    if passing:
        return max(passing, key=lambda r: (r['overlap'], -r['rank']))
    return dict(group[0], accepted=False)


def validate(groups, rows, records):
    if list(groups) != [i for i in range(len(rows)) if len(eligible(rows,i))]:
        raise ValueError('Missing query')
    for i, g in groups.items():
        ids = set(eligible(rows,i))
        found = {r['match'] for r in g}
        if not found <= ids or len(found)!=min(5,len(ids)) or [r['rank'] for r in g]!=list(range(1,len(found)+1)):
            raise ValueError('Malformed shortlist')
    if {key(r) for r in allocate(records)} != {key(r) for r in records if 'accepted' in r}:
        raise ValueError('Incomplete ICP budget')


def analyze(records, rows, world, k):
    groups = defaultdict(list)
    for r in records:
        groups[r['query']].append(r)
    validate(groups, rows, records)
    selected = [choose(g[:k]) for g in groups.values()]
    scored = evaluate(rows, selected, world)
    xy = world[:,:2,3]
    def positive(r):
        return np.linalg.norm(xy[r['query']]-xy[r['match']]) <= 5
    ranked = [r for r in records if r['rank']<=k]
    tested = [r for r in ranked if 'accepted' in r]
    def hits(pool):
        return len({r['query'] for r in pool if positive(r)})
    good = [r for r in scored if r['accepted'] and r['distance_m']<=5]
    result = stats(scored,'accepted')
    result.update(hits=hits(ranked), budget_hits=hits(tested), fits=len(tested),
                  errors=sum('error' in r for r in tested),
                  negatives=sum(not positive(r) for r in tested),
                  false_pairs=sum(r['accepted'] and not positive(r) for r in tested),
                  pose_ok=sum(r['translation_m']<=1 and r['yaw_deg']<=5 for r in good),
                  log_pairs=len({(rows[r['query']]['log'],rows[r['match']]['log']) for r in good}))
    for field in ('translation_m','yaw_deg'):
        result[field] = float(np.median([r[field] for r in good])) if good else None
    for s,r in zip(scored,selected):
        s.pop('threshold')
        s.pop('raw')
        s['rank'] = r['rank']
        s['tested'] = 'accepted' in groups[r['query']][r['rank']-1]
    return result,scored


def main():
    rows, ref, old = [json.loads((OUT/f'{n}.json').read_text())
                      for n in ('queries','reference','matches')]
    world = np.stack([transform(ref[r['name']]) for r in rows])
    arms = json.loads((DEST/'candidates.json').read_text())
    fine = [r for r in arms['fine'] if r['rank']==1]
    if [(r['query'],r['match']) for r in fine] != [(r['query'],r['match']) for r in old]:
        raise ValueError('V5.4 top one mismatch')
    baseline = evaluate(rows,old,world)
    summary = {'v54':stats(baseline,'accepted')}
    prior = {r['query'] for r in baseline if r['accepted'] and r['distance_m']<=5}
    detail = []
    for name, records in arms.items():
        for k in (1,5):
            label = f'{name}_{k}'
            info, scored = analyze(records,rows,world,k)
            current = {r['query'] for r in scored if r['accepted'] and r['distance_m']<=5}
            info.update(gained=len(current-prior), lost=len(prior-current))
            summary[label] = info
            detail.extend(dict(arm=label,**r) for r in scored)
    with (DEST/'queries.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=detail[0].keys())
        writer.writeheader()
        writer.writerows(detail)
    data = json.dumps(summary,indent=2,default=int,allow_nan=False)
    (DEST/'metrics.json').write_text(data)
    print(data)


if __name__ == '__main__':
    main()
