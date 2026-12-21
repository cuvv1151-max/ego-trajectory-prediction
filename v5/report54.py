"""Score a completed retrieval run. Reference poses enter only here."""
import csv
import json
import numpy as np
from v4.audit import transform
from v5.retrieve54 import OUT, eligible


def stats(records, flag):
    selected = [r for r in records if r[flag]]
    good = sum(r['distance_m'] <= 5 for r in selected)
    positives = sum(r['nearest_m'] <= 5 for r in records)
    return dict(returned=len(selected), tp=good, fp=len(selected)-good,
                missed=positives-good, precision=good/len(selected) if selected else None,
                recall=good/positives if positives else None)


def evaluate(rows, matches, world):
    records = []
    if [m['query'] for m in matches] != [i for i in range(len(rows)) if eligible(rows,i).size]:
        raise ValueError('Incomplete or duplicate query set')
    for m in matches:
        i, j = m['query'], m['match']
        ids = eligible(rows, i)
        if j not in ids:
            raise ValueError('Invalid candidate')
        d = np.linalg.norm(world[:, :2, 3]-world[i, :2, 3], axis=1)
        rec = dict(query=i, match=j, nearest_m=d[ids].min(), distance_m=d[j],
                   raw=True, threshold=m['score'] >= .68, accepted=m['accepted'],
                   score=m['score'], overlap=m.get('overlap'), error=m.get('error'),
                   translation_m=None, yaw_deg=None)
        if 'matrix' in m:
            expected = np.linalg.inv(world[j]) @ world[i]
            delta = np.linalg.inv(expected) @ np.array(m['matrix'])
            rec.update(translation_m=np.linalg.norm(delta[:3,3]),
                       yaw_deg=abs(np.degrees(np.arctan2(delta[1,0],delta[0,0]))))
        records.append(rec)
    return records


def main():
    rows, matches, ref = [json.loads((OUT/f'{n}.json').read_text())
                          for n in ('queries','matches','reference')]
    world = np.stack([transform(ref[r['name']]) for r in rows])
    records = evaluate(rows, matches, world)
    with (OUT/'evaluation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    summary = {k:stats(records,k) for k in ('raw','threshold','accepted')}
    good = [r for r in records if r['accepted'] and r['distance_m'] <= 5]
    summary.update(scans=len(rows), queries=len(records),
                   positive_queries=int(sum(r['nearest_m'] <= 5 for r in records)),
                   fit_errors=sum(bool(r['error']) for r in records),
                   true_log_pairs=len({(rows[r['query']]['log'],rows[r['match']]['log']) for r in good}),
                   within_1m_5deg=int(sum(r['translation_m']<=1 and r['yaw_deg']<=5 for r in good)))
    for key in ('translation_m','yaw_deg'):
        summary[key+'_median'] = float(np.median([r[key] for r in good])) if good else None
    data = json.dumps(summary, indent=2, allow_nan=False, default=int)
    (OUT/'metrics.json').write_text(data)
    print(data)


if __name__ == '__main__':
    main()
