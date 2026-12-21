"""Audit V4.3c from logits and compare image-level presence with COCO predictions."""
import json
import csv
import os
from pathlib import Path
from collections import Counter
from v4 import choice43 as c, v43b as v
from v4.detect44 import BASE, KIT, digest, CLASSES

RUN = c.ROOT.parent/'choice43_b23c1d7cfb5df2e9'


def status(h,g):
    if h==v.UNSURE:
        return 'unknown'
    if g==v.UNSURE:
        return 'abstain'
    return 'ok' if h==g else ('FP' if g==v.YES else 'FN')


def presence(boxes,field):
    cats = set(CLASSES.values())-{'person'} if field=='vehicle' else {'person'}
    return v.YES if any(b['category'] in cats for b in boxes) else v.NO


def majority(rows):
    counts = Counter(r['human'] for r in rows)
    return max(counts[v.YES],counts[v.NO])


def run(mode='detect'):
    tasks,key = v.manifest(c.ROOT)
    labels = v.validate(v.read(c.LABELS),tasks,key)
    scores = v.read(RUN/'metrics.json')
    if digest(c.LABELS)!=scores['labels_sha256']:
        raise ValueError('Label drift')
    out = BASE/mode
    data = v.read(out/'predictions.json')
    images = data['rows']
    if [x['task'] for x in images]!=v.read(KIT/'tasks.json') or data['task']!=mode:
        raise ValueError('Detector inputs changed')
    lookup = {v.uid(x['task']):x for x in images}
    if len(lookup)!=72:
        raise ValueError('Detector views')
    for x in images:
        if digest(KIT/x['task']['image'])!=x['task']['sha256']:
            raise ValueError('Image drift')
        x['src'] = os.path.relpath(KIT/x['task']['image'],out).replace(chr(92),'/')
        x['checks'] = []
    rows = []
    for i,t in enumerate(tasks):
        x = lookup[v.uid(t)]
        if x['task']['sha256']!=t['sha256']:
            raise ValueError('Unpaired view')
        x['frame'] = t['frame']
        pred = c.decode(v.read(RUN/f'{i:03}.json'),t,scores['version'])
        for field,g in pred.items():
            h = labels[v.uid(t)][field]
            y = presence(x['boxes'],field) if field in ('vehicle','pedestrian') else ''
            row = dict(frame=t['frame'],camera=t['camera'],field=field,human=h,model=g,
                       status=status(h,g),yolo=y,yolo_status=status(h,y) if y else '')
            rows.append(row)
            x['checks'].append(row)
    by_field = {f:[r for r in rows if r['field']==f] for f in c.QUESTIONS}
    if v.metrics(rows)!=scores['overall'] or {f:v.metrics(a) for f,a in by_field.items()}!=scores['by_field']:
        raise ValueError('Failed to reproduce V4.3c')
    report = dict(qwen=scores,majority_correct=sum(map(majority,by_field.values())),
                  by_camera={cam:v.metrics([r for r in rows if r['camera']==cam]) for cam in sorted({r['camera'] for r in rows})},
                  detector_counts=Counter(b['category'] for x in images for b in x['boxes']),
                  detector={f:v.metrics([dict(r,model=r['yolo']) for r in by_field[f]]) for f in ['vehicle','pedestrian']})
    for subset,name in [(rows,'paired'),([r for r in rows if r['status']!='ok'],'review')]:
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
            w=csv.DictWriter(file,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(subset)
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    html = Path(__file__).with_name('review44.html').read_text(encoding='utf8')
    (out/'review.html').write_text(html.replace('/*DATA*/',json.dumps(images).replace('<',r'\u003c')),encoding='utf8')
    print(report['detector_counts'],report['detector'])
    print('Majority',report['majority_correct'],'Camera FP FN abstained',
          {k:(a['fp'],a['fn'],a['abstained']) for k,a in report['by_camera'].items()})


if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
