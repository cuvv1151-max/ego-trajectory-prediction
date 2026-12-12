"""One six-second episode per eligible scene."""
import sys
import hashlib
import json
import re
import sqlite3
import zipfile
from pathlib import Path
from contextlib import closing
import numpy as np

ROOT = Path("artifacts/joint")


def prepare(archive, part="dev"):
    if part not in ("train", "dev", "test"):
        raise ValueError(part)
    split = json.loads((ROOT/"split.json").read_text())
    selected = sorted((d for d,v in split.items() if v==part),
                      key=lambda d:hashlib.sha256(("ppo-v1:"+d).encode()).digest())
    if part=="train":
        selected = selected[:24]
    with np.load(ROOT/(part+".npz")) as z:
        _, idx = np.unique(z["S"],return_index=True)
        idx = idx[np.isin(z["parent"][idx],selected)]
        starts = dict(zip(z["T"][idx],idx))
        parents,tokens,inputs = z["parent"],z["T"],z["X"]
    trials, states, boxes, times = [], [], [], []
    counts = [0]
    skipped = 0
    with zipfile.ZipFile(archive) as z:
        files = sorted(k for k in z.namelist() if k.endswith(".db") and
                       (re.sub(r"_\d+_\d+$","",Path(k).stem)) in selected)
        assert files and (part!="dev" or len(files)==127)
        for j,member in enumerate(files):
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(z.read(member))
                db.execute("pragma query_only=ON")
                scenes = {}
                for s,k,t,*row in db.execute(
                    "select l.scene_token,l.token,l.timestamp,e.x,e.y,e.qw,e.qx,e.qy,e.qz "
                    "from lidar_pc l join ego_pose e on e.token=l.ego_pose_token order by l.timestamp"):
                    if s:
                        scenes.setdefault(s,[]).append((k,t,row))
                vehicles = {k:i+1 for i,(k,) in enumerate(db.execute(
                    "select t.token from track t join category g on t.category_token=g.token "
                    "where g.name='vehicle' order by t.token"))}
                for records in scenes.values():
                    matches = [(q,starts[r[0].hex()]) for q,r in enumerate(records) if r[0].hex() in starts]
                    if not matches:
                        continue
                    (q,i), = matches
                    ts = np.array([r[1] for r in records])
                    grid = np.arange(ts[0],ts[-1]+1,500000)
                    nearest = np.searchsorted(ts,grid)
                    nearest -= abs(ts[nearest-1]-grid)<abs(ts[nearest]-grid)
                    h = np.flatnonzero(nearest==q)[0]
                    ticks = ts[q]+np.arange(61)*100000
                    future = np.searchsorted(ts,ticks,side="right")-1
                    if h<4 or (ticks-ts[future]).max()>90000:
                        skipped += 1
                        continue
                    ids = np.r_[nearest[h-4:h],future]
                    x,y,w,qx,qy,qz = np.array([records[k][2] for k in ids]).T
                    yaw = np.arctan2(2*(w*qz+qx*qy),1-2*(qy*qy+qz*qz))
                    c,s = np.cos(yaw[4]),np.sin(yaw[4])
                    hist = np.column_stack([x[:4]-x[4],y[:4]-y[4]]) @ np.array([[c,-s],[s,c]])
                    np.testing.assert_allclose(hist.ravel(),inputs[i,:8],atol=1e-5)
                    trials.append(i)
                    states.append(np.column_stack([x,y,yaw]))
                    times.append((ts[ids]-ts[q])/1e6)
                    for k in ids:
                        for tr,*box in db.execute(
                                "select track_token,x,y,yaw,length,width from lidar_box where lidar_pc_token=?",
                                (records[k][0],)):
                            if tr in vehicles:
                                boxes.append([vehicles[tr],*box])
                        counts.append(len(boxes))
            if j%30==0:
                print(j,len(trials),flush=True)
    assert len(trials)+skipped==len(starts)
    boxes = np.array(boxes)
    assert np.isfinite(boxes).all() and (boxes[:,4:]>0).all()
    print("kept/skipped/drives/boxes",len(trials),skipped,len(set(parents[trials])),len(boxes))
    assert set(parents[trials])==set(selected)
    name = "replay.npz" if part=="dev" else f"ppo_{part}.npz"
    np.savez(ROOT/name,idx=trials,poses=states,times=times,boxes=boxes,
             offsets=counts,T=tokens[trials],parent=parents[trials])


if __name__=="__main__":
    prepare(*sys.argv[1:])
