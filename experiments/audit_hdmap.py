"""Replay saved geometry checkpoints on the 552 changed windows."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from experiments.train_hdmap import inputs, OUT, SEEDS, clear_lead, expand, predict
from experiments.train_joint import checkpoint
from src.features.hdmap import read_map, inside, project


def replay(path):
    torch.set_num_threads(3)
    x,a,y,b,groups,parents,f = inputs("dev")
    mask = groups["removed"]
    x,a,y,b,f = x[mask],a[mask],y[mask],b[mask],f[mask]
    with np.load(OUT/"poses_dev.npz") as z, np.load(OUT/"map_dev.npz") as m:
        np.testing.assert_array_equal(z["T"],m["T"])
        poses,ids = z["poses"][mask],z["T"][mask]
    runs = []
    for seed in SEEDS:
        pack = torch.load(OUT/f"hdmap_geometry_{seed}.pt",map_location="cpu",weights_only=True)
        model = expand(checkpoint("mixed",seed))
        model.load_state_dict(pack["state"])
        geo = ((f-pack["map_mean"])/pack["map_std"]).clamp(-5,5)
        errs = []
        for raw in [x,clear_lead(x,np.ones(len(x),bool))]:
            u = torch.cat([(raw-pack["mu"])/pack["sd"],geo],1)
            errs.append(predict(model,u,a,pack["scale"],b,y)[:,0])
        runs.append(errs)
    pre,post = np.mean(runs,0)
    x = x.numpy()
    c,s = np.cos(poses[:,2]),np.sin(poses[:,2])
    dx,dy = x[:,13:15].T
    xy = poses[:,:2] + np.column_stack([c*dx-s*dy,s*dx+c*dy])
    tree = cKDTree(xy)
    lines,areas,_,_ = read_map(path)
    angle = np.full(len(x),np.nan)
    for k,ring in areas.items():
        if k>0:
            j = inside(tree,ring)
            if len(j):
                heading = project(lines[k],xy[j])[2]
                angle[j] = np.rad2deg(np.abs(np.angle(np.exp(1j*(heading-poses[j,2])))))
    assert np.isfinite(angle).all()
    opposite = angle>=135
    backward = (x[:,19]>0)&(x[:,20]<-1)
    with (OUT/"map_cases.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow("token parent dx dy lane_angle_deg velocity_known vx before after".split())
        writer.writerows(zip(ids,parents[mask],dx,dy,angle,x[:,19],x[:,20],pre,post))
    with (OUT/"hdmap_direction.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow("subset windows improved before_ADE after_ADE".split())
        for name,m in [("all",angle>=0),("opposite_and_backward",opposite&backward),
                       ("opposite_other",opposite&~backward),("aligned",angle<=45),
                       ("oblique",(angle>45)&~opposite)]:
            if m.any():
                row = [name,m.sum(),(post[m]<pre[m]).sum(),pre[m].mean(),post[m].mean()]
                print(*row)
                writer.writerow(row)


if __name__=="__main__":
    replay(Path(sys.argv[1]))
