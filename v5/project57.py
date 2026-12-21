"""Offline camera projection preserving original scan indices."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from v4.audit import transform,project
from v5.prepare57 import BASE,OUT,KIT,ROOT


def indexed(points,lidar,cam,K,size):
    rel = np.linalg.solve(cam,lidar)
    xyz = points@rel[:3,:3].T+rel[:3,3]
    ids = np.flatnonzero((xyz[:,2]>1)&np.isfinite(xyz).all(axis=1))
    pts = xyz[ids]@K.T
    uv = pts[:,:2]/pts[:,2,None]
    mask = ((uv>=0)&(uv<size)).all(axis=1)
    ids,uv = ids[mask],uv[mask]
    depth = xyz[ids,2]
    # Keep nearest return per 4x4 pixel cell, ties resolved by scan order.
    bins = (uv//4).astype(int)
    keys = bins[:,0]+bins[:,1]*int(np.ceil(size[0]/4))
    order = np.argsort(depth,kind='stable')
    chosen = order[np.unique(keys[order],return_index=True)[1]]
    visible = np.zeros(len(ids),bool)
    visible[chosen] = True
    return ids,uv,depth,visible


def main():
    tasks = json.loads((KIT/'tasks.json').read_text())
    subset,poses = json.loads((BASE/'subset.json').read_text())
    cal = {r['token']:r for r in json.loads((BASE/'meta/calibrated_sensor.json').read_text())}
    def world(r):
        return transform(poses[r['ego_pose_token']])@transform(cal[r['calibrated_sensor_token']])
    totals = []
    for token in dict.fromkeys(t['token'] for t in tasks):
        rows = {r['filename'].split('/')[1]:r for r in subset[token]}
        laser = rows['LIDAR_TOP']
        name = Path(laser['filename']).name
        path = ROOT/'repeat/scans'/name
        if not path.exists():
            path = Path('artifacts/v42/cache')/name
        points = np.fromfile(path,'<f4').reshape(-1,5)[:,:3]
        folder = OUT/token
        folder.mkdir(exist_ok=True)
        np.savez(folder/'scan.npz',points=points,world=world(laser))
        covered = np.zeros(len(points),bool)
        for task in [t for t in tasks if t['token']==token]:
            channel = task['camera']
            cam = rows[channel]
            size = (cam['width'],cam['height'])
            with Image.open(KIT/task['image']) as im:
                if im.size!=size or Path(cam['filename']).name!=Path(task['image']).name:
                    raise ValueError(channel)
                im.verify()
            args = points,world(laser),world(cam),np.array(cal[cam['calibrated_sensor_token']]['camera_intrinsic']),size
            ids,uv,z,keep = indexed(*args)
            old,depth = project(*args)
            np.testing.assert_allclose(uv,old)
            np.testing.assert_allclose(z,depth)
            covered[ids[keep]]=True
            np.savez(folder/(channel+'.npz'),ids=ids[keep],uv=uv[keep],z=z[keep],size=size)
            totals.append([len(ids),int(keep.sum()),abs(cam['timestamp']-laser['timestamp'])/1000])
        print(token[:6],len(points),int(covered.sum()))
    a = np.array(totals)
    stats = dict(views=len(a),projections=int(a[:,0].sum()),kept=int(a[:,1].sum()),
                 abs_dt_ms_p50_p95_max=np.percentile(a[:,2],[50,95,100]).tolist())
    (OUT/'projection.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    main()
