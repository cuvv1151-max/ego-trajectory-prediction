"""Blind annotation and paired scoring for the private V4.3 pilot."""
import argparse
import base64
import csv
import json
from collections import Counter
from pathlib import Path

from v4.vlm import FIELDS, digest, parse, unique

YES, NO, UNSURE = STATES = ('visible', 'not_seen', 'uncertain')
SCHEMA = 'v43b-1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def uid(task):
    return task['token'] + '/' + task['camera']


def manifest(root):
    tasks = sorted(read(root/'tasks.json'), key=lambda t: (t['camera'] != 'CAM_FRONT', t['frame'], t['camera']))
    if not tasks or len({uid(t) for t in tasks}) != len(tasks):
        raise ValueError('Missing or duplicate task')
    for task in tasks:
        path = (root/task['image']).resolve()
        if not path.is_relative_to((root/'images').resolve()) or digest(path.read_bytes()) != task['sha256']:
            raise ValueError('Image mismatch '+uid(task))
    return tasks, digest(json.dumps(tasks, sort_keys=True).encode())


def build(root, out):
    tasks, key = manifest(root)
    data = dict(schema=SCHEMA, dataset=key, fields=FIELDS, states=STATES, images=[])
    for t in tasks:
        jpg = base64.b64encode((root/t['image']).read_bytes()).decode()
        data['images'].append(dict(id=uid(t), scene=t['scene'], frame=t['frame'], camera=t['camera'], jpg=jpg))
    html = Path(__file__).with_name('annotate.html').read_text(encoding='utf-8-sig')
    payload = json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')
    out.mkdir(parents=True, exist_ok=True)
    (out/'annotate.html').write_text(html.replace('/*DATA*/null',payload),encoding='utf8')
    print(out/'annotate.html',len(tasks),'images',len(tasks)*len(FIELDS),'judgments')


def validate(labels, tasks, key):
    if labels.get('schema') != SCHEMA or labels.get('dataset') != key:
        raise ValueError('Wrong annotation version or dataset')
    answers = labels['answers']
    if not isinstance(answers,dict) or set(answers) != {uid(t) for t in tasks}:
        raise ValueError('Wrong task IDs')
    for values in answers.values():
        if not isinstance(values,dict) or set(values)-set(FIELDS) or any(v not in STATES for v in values.values()):
            raise ValueError('Invalid annotation')
    return answers


def load_predictions(folder, tasks):
    if not folder.is_dir():
        raise ValueError('Predictions directory missing')
    inputs = {uid(t):t for t in tasks}
    results = {}
    settings = None
    for path in sorted(folder.iterdir()):
        if path.suffix not in ('.json','.invalid'):
            continue
        rec = read(path)
        k = uid(rec['input'])
        if inputs.get(k) != rec['input']:
            raise ValueError('Prediction input mismatch '+k)
        if not isinstance(rec['settings'],dict) or (settings is not None and settings != rec['settings']):
            raise ValueError('Mixed runs')
        settings = rec['settings']
        if path.suffix == '.invalid':
            results.setdefault(k, None)  # A successful retry supersedes an invalid attempt.
            continue
        if k in results and results[k] is not None:
            raise ValueError('Duplicate prediction '+k)
        parsed = parse(rec['raw'])
        if parsed != rec['result']:
            raise ValueError('Raw response differs from parsed fields')
        results[k] = parsed
    return results, settings


def ratio(a,b):
    return a/b if b else None


def metrics(rows):
    pairs = Counter((r['human'],r['model']) for r in rows)
    tp,tn,fp,fn = (pairs[p] for p in [(YES,YES),(NO,NO),(NO,YES),(YES,NO)])
    decided = tp+tn+fp+fn
    known = sum(r['human'] in (YES,NO) for r in rows)
    valid = sum(r['human'] in STATES and r['model'] in STATES for r in rows)
    return dict(total=len(rows),unlabeled=sum(not r['human'] for r in rows),
                human_uncertain=sum(r['human']==UNSURE for r in rows),
                known=known, decided=decided, tp=tp,tn=tn,fp=fp,fn=fn,
                abstained=pairs[YES,UNSURE]+pairs[NO,UNSURE],
                coverage=ratio(decided,known),correct_over_known=ratio(tp+tn,known),
                accuracy_decided=ratio(tp+tn,decided),precision=ratio(tp,tp+fp),
                recall_decided=ratio(tp,tp+fn),f1_decided=ratio(2*tp,2*tp+fp+fn),
                agreement_3way=ratio(sum(pairs[s,s] for s in STATES),valid))


def evaluate(root, out, labels, folder):
    tasks,key = manifest(root)
    answers = validate(read(labels),tasks,key)
    results, settings = load_predictions(folder,tasks)
    rows = []
    for t in tasks:
        k = uid(t)
        pred = results.get(k)
        for field in FIELDS:
            truth = answers[k].get(field,'')
            guess = pred[field] if pred else ('invalid' if k in results else 'missing')
            rows.append(dict(frame=t['frame'],camera=t['camera'],token=t['token'],field=field,
                             human=truth,model=guess))
    scores = {f:metrics([r for r in rows if r['field']==f]) for f in FIELDS}
    summary = dict(dataset=key,labels_sha256=digest(labels.read_bytes()),settings=settings,
                   images=len(tasks),valid_images=sum(bool(p) for p in results.values()),
                   invalid_images=sum(p is None for p in results.values()),missing_images=len(tasks)-len(results),
                   overall=metrics(rows),by_field=scores,
                   by_camera={c:metrics([r for r in rows if r['camera']==c]) for c in sorted({t['camera'] for t in tasks})})
    summary['complete'] = summary['valid_images']==len(tasks) and summary['overall']['unlabeled']==0
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    with (out/'pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('COMPLETE' if summary['complete'] else 'PARTIAL',summary['valid_images'],'valid images')
    print(summary['overall'])
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['build','score'])
    p.add_argument('--root',type=Path,default=Path('artifacts/v43/pilot'))
    p.add_argument('--out',type=Path,default=Path('artifacts/v43b'))
    p.add_argument('--labels',type=Path)
    p.add_argument('--predictions',type=Path)
    a = p.parse_args()
    if a.mode=='build':
        build(a.root,a.out)
    else:
        evaluate(a.root,a.out,a.labels or a.out/'labels.json',a.predictions or a.root/'predictions')
