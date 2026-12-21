"""Post-hoc global XY and vertical decomposition. Does not select the winner."""
import csv
import json
import numpy as np

from v4.audit import transform
from v5.paired52 import ROOT, SCENES, ARMS, ATE


def diagnose():
    with (ROOT/'paired.csv').open() as f:
        metrics={(r['scene'],r['arm']):r for r in csv.DictReader(f)}
    rows=[]
    for s in SCENES:
        ref=np.stack([transform(p) for p in json.loads((ROOT/s/'reference.json').read_text())])
        for a in ARMS:
            with np.load(ROOT/s/(a+'.npz')) as f:
                poses=f['poses']
            err=(ref[0]@poses)[:,:3,3]-ref[:,:3,3]
            xy=np.sqrt(np.mean(np.sum(err[:,:2]**2,axis=1)))
            vertical=np.sqrt(np.mean(err[:,2]**2))
            np.testing.assert_allclose(np.hypot(xy,vertical),float(metrics[s,a][ATE]),atol=1e-7)
            rows.append(dict(scene=s,arm=a,xy_rmse_m=xy,z_difference_rmse_m=vertical,
                             reference_z_span_m=np.ptp(ref[:,2,3]),final_xy_m=np.linalg.norm(err[-1,:2])))
            print(s,a,round(xy,4),round(vertical,4))
    with (ROOT/'planar.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for a in ARMS:
        print(a,'mean XY',np.mean([r['xy_rmse_m'] for r in rows if r['arm']==a]))


if __name__=='__main__':
    diagnose()
