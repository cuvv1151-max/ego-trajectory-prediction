"""Training audit and frozen directed-corridor replay."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from experiments.braking import episodes, load_student, measure, align, OUT, SEEDS, read_replay
from experiments.holdout import manifest, LOCK
from experiments.closed_loop import run
from experiments.replay_policy import observations
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from src.features.hdmap import read_map
from src.features.corridor import fill
from src.features.signals import SignalContext


def masks(d):
    g = groups(d)
    def speed(i,j):
        return np.linalg.norm(d["poses"][:,j,:2]-d["poses"][:,i,:2],axis=1)/(d["times"][:,j]-d["times"][:,i])
    g["slowing"] = speed(3,4)-speed(29,34)>1
    return g


def audit(path,city):
    d = read_replay(city) if city=="train" else episodes(city)
    layers = read_map(path)
    signals = OUT / ("boston/signals.npz" if city=="boston" else f"signals_{city}.npz")
    light = SignalContext(path,layers,signals,d).features(d["poses"][:,4],0)
    args = d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],list(range(5))
    x,_ = observations(*args)
    before = x.copy()
    info = fill(x,*args,layers)
    changed = info[:,0]>0
    np.testing.assert_array_equal(x[~changed],before[~changed])
    assert not (before[changed,12]>0).any()
    g = masks(d)
    empty = before[:,12]==0
    # Descriptive tags for observed histories. They may overlap.
    red = (light[:,2]>0) & (np.linalg.norm(d["poses"][:,4:,:2]-d["poses"][:,4:5,:2],axis=2).max(1)<=light[:,1]+3)
    speed_end = np.linalg.norm(d["poses"][:,-1,:2]-d["poses"][:,-6,:2],axis=1)/(d["times"][:,-1]-d["times"][:,-6])
    from src.features.hdmap import match
    _,geo,_,_ = match(d["poses"][:,4,:2],d["poses"][:,4,2],*layers[:3])
    # Retain labels for analysis only. No future observations are passed to fill.
    slow_track = changed & (np.abs(x[:,20])<.5)
    near_strip = changed & (np.abs(x[:,14])<3)
    red_stop = red & (speed_end<.5) & (-x[:,6]/x[:,11]>1)
    # A lateral approach toward the ego axis is a screen for possible cut-ins.
    # Do not use this tag to inject an adjacent-lane vehicle into the policy.
    crossing = np.zeros(len(x),bool)
    for i in np.flatnonzero(empty):
        q = d["offsets"][65*i:65*i+6]
        px,py,yaw = d["poses"][i,4]
        c,s = np.cos(yaw),np.sin(yaw)
        rot = np.array([[c,-s],[s,c]])
        prev = [{v[0]:v[1:3] for v in d["boxes"][q[j]:q[j+1]]} for j in (2,3)]
        for v in d["boxes"][q[4]:q[5]]:
            if any(v[0] not in p for p in prev) or np.cos(v[3]-yaw)<.8:
                continue
            xy = (np.vstack([prev[0][v[0]],prev[1][v[0]],v[1:3]])-[px,py]) @ rot
            lon,lat = xy[-1]
            if 0<lon<40 and 2<=abs(lat)<=5 and np.all(np.diff(abs(xy[:,1]))<-.1):
                inward = (abs(xy[0,1])-abs(lat))/(-d["times"][i,2])
                if abs(lat)-2*inward<1.5:
                    crossing[i] = True
                    break
    flags = [empty,changed,info[:,0]==1,info[:,0]==2,info[:,2]>0,info[:,3]>0,
             changed & (info[:,6]>=.01),info[:,4]>0,info[:,5]>0,red_stop,geo[:,5]>0,slow_track,near_strip,crossing]
    distances = []
    for label,values in [("original",np.abs(before[~empty,14])),("filled",np.abs(x[changed,14]))]:
        distances.append([city,label,len(values),*np.quantile(values,[.5,.9,1]),(values>=2).sum()])
    save("corridor_offsets_"+city,"city source episodes median_m p90_m max_m at_least_2m",distances)
    rows = []
    for key,mask in [("all",g["all"]),("slowing",g["slowing"]),("slowing_empty",g["slowing"] & empty),
                     ("slowing_filled",g["slowing"] & changed)]:
        row = [city,key,mask.sum(),*[(f&mask).sum() for f in flags]]
        rows.append(row)
        print(*row,flush=True)
    save("corridor_audit_"+city,"city subset episodes empty filled same successor inward lead_drop curved "
         "history_reject fork red_stop junction slow_track near_strip approach_proxy",rows)
    np.savez(OUT/f"corridor_initial_{city}.npz",idx=d["idx"],empty=empty,info=info,slow_track=slow_track,near_strip=near_strip,approach=crossing,red_stop=red_stop,junction=geo[:,5]>0)


def replay(path,city,seed,mode="corridor"):
    assert mode in ("corridor","moving")
    assert seed in SEEDS and manifest()==json.loads(LOCK.read_text())
    d = episodes(city)
    layers = read_map(path)
    model = load_student(layers,d["parent"],seed,"student")
    log = []
    def hook(*args):
        raw = args[0]
        saved = raw.copy()
        info = fill(*args,layers)
        if mode=="moving":
            reject = (info[:,0]>0) & (raw[:,20]<.5)
            raw[reject] = saved[reject]
            info[reject,:4] = 0
            info[reject,6] = 0
        log.append(info)
    trace = run(model,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],lead_hook=hook)
    assert len(log)==12
    with np.load(OUT/f"corridor_initial_{city}.npz") as z:
        np.testing.assert_array_equal(z["idx"],d["idx"])
        if mode=="corridor":
            np.testing.assert_allclose(z["info"],log[0])
        else:
            assert (log[0][:,0] <= z["info"][:,0]).all()
    pose = align(trace,d["times"][:,4:])
    stats = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],list(layers[1].values())+layers[2],trace)
    stats["reaches_2m"] = (np.linalg.norm(pose[:,:,:2]-pose[:,:1,:2],axis=2).max(1)>=2).astype(float)
    assert all(np.isfinite(v).all() for v in stats.values())
    print(city,seed,stats["mean_error"].mean(),flush=True)
    np.savez(OUT/f"{mode}_{city}_{seed}.npz",idx=d["idx"],log=log,trace=trace,**stats)


if __name__=="__main__":
    torch.set_num_threads(3)
    path,city = Path(sys.argv[1]),sys.argv[2]
    if len(sys.argv)==3:
        audit(path,city)
    else:
        replay(path,city,int(sys.argv[3]),*sys.argv[4:])
