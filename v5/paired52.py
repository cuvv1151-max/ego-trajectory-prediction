"""Reproducible paired V5.2 runs with explicit scene-level selection."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from v4.audit import transform
from v5.evaluate import evaluate
from v5.odometry import run
from v5.prepare52 import ROOT, SCENES

ARMS = {'base':1., 'wide':2.}
ATE = 'ate_rmse_m'
TRANS = 'rpe_1s_translation_rmse_m'
ROT = 'rpe_1s_rotation_rmse_deg'
METRICS = (ATE,TRANS,ROT,'final_position_error_m','mean_ms','p95_ms')


def fingerprint(root, data):
    sha = hashlib.sha256((root/'input.json').read_bytes())
    for name in data['names']:
        raw = (root/'scans'/name).read_bytes()
        if not raw or len(raw)%20 or not np.isfinite(np.frombuffer(raw,'<f4').reshape(-1,5)[:,:3]).all():
            raise ValueError(name)
        sha.update(hashlib.sha256(raw).digest())
    return sha.hexdigest()


def replay(root, arm, signature):
    dest = root/(arm+'.npz')
    stamp = root/(arm+'.json')
    config = dict(scale=ARMS[arm],inputs=signature,solver=hashlib.sha256(
        Path(__file__).with_name('odometry.py').read_bytes()).hexdigest())
    if dest.exists() and stamp.exists():
        if json.loads(stamp.read_text()) == dict(config,output=hashlib.sha256(dest.read_bytes()).hexdigest()):
            print('Verified existing',dest,flush=True)
            return
        raise ValueError('Stale run. Use a fresh folder for changed inputs or solver.')
    tmp = dest.with_suffix('.partial.npz')
    run(root,output=tmp,anchor_scale=ARMS[arm])
    tmp.replace(dest)
    stamp.write_text(json.dumps(dict(config,output=hashlib.sha256(dest.read_bytes()).hexdigest())))


def score(root, arm, times, reference):
    with np.load(root/(arm+'.npz')) as f:
        poses,stats=f['poses'],f['stats']
        if not np.array_equal(times,f['times']) or not np.isfinite(poses).all() or not np.isfinite(stats).all():
            raise ValueError('Incomplete estimate')
        np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1.,atol=1e-8)
    s,_,errors=evaluate(times,poses,reference)
    s.update(mean_ms=float(stats[:,3].mean()),p95_ms=float(np.percentile(stats[:,3],95)),
             over_50ms=int(sum(stats[:,3]>50)),limit_hits=int(sum(stats[:,0]>=12)))
    return dict(scene=root.name,arm=arm,**s),errors


def decide(rows):
    lookup={(r['scene'],r['arm']):r for r in rows}
    keys={(s,a) for s in SCENES for a in ARMS}
    if set(lookup)!=keys or len(rows)!=len(keys):
        raise ValueError('Missing or duplicate run')
    means={a:{k:float(np.mean([lookup[s,a][k] for s in SCENES])) for k in METRICS} for a in ARMS}
    wins=sum(lookup[s,'wide'][ATE]<lookup[s,'base'][ATE] for s in SCENES)
    diff={k:means['wide'][k]-means['base'][k] for k in METRICS}
    passed=wins>=3 and diff[ATE]<0 and diff[TRANS]<=0 and diff[ROT]<=0
    return dict(means=means,wide_minus_base=diff,ate_wins=wins,selected='wide' if passed else 'base')


def batch():
    rows=[]
    for i,s in enumerate(SCENES):
        root=ROOT/s
        data=json.loads((root/'input.json').read_text())
        sig=fingerprint(root,data)
        for arm in list(ARMS)[::(-1 if i%2 else 1)]:
            print('Running',s,arm,flush=True)
            replay(root,arm,sig)
        if fingerprint(root,data)!=sig:
            raise ValueError('Input changed')
        ref=json.loads((root/'reference.json').read_text())
        times=np.array(data['times'])
        np.testing.assert_array_equal(times,[p['timestamp'] for p in ref])
        reference=np.stack([transform(p) for p in ref])
        series=[(times-times[0])/1e6]
        for arm in ARMS:
            row,err=score(root,arm,times,reference)
            series.append(err)
            rows.append(row)
            print(s,arm,row[ATE],flush=True)
        np.savetxt(root/'errors.csv',np.column_stack(series),delimiter=',',header='seconds,base_m,wide_m',comments='')
    decision=decide(rows)
    with (ROOT/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/'decision.json').write_text(json.dumps(decision,indent=2,allow_nan=False))
    print(decision)


if __name__=='__main__':
    batch()
