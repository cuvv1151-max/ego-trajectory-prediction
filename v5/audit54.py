"""Reference-only loop opportunity audit. Never used as a loop measurement."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from v4.subset import rows

OUT=Path('artifacts/v54')
META=Path('artifacts/v41/meta')


def collect():
    scenes={s['token']:s for s in rows(META/'scene.json')}
    samples={r['token']:scenes[r['scene_token']]['name'] for r in rows(META/'sample.json')}
    scans={r['ego_pose_token']:r for r in rows(META/'sample_data.json')
           if r['is_key_frame'] and r['filename'].startswith('samples/LIDAR_TOP/')}
    poses={p['token']:p for p in rows(META/'ego_pose.json') if p['token'] in scans}
    tracks={s['name']:[] for s in scenes.values()}
    for token,r in scans.items():
        p=poses[token]
        if p['timestamp']!=r['timestamp']:
            raise ValueError(token)
        tracks[samples[r['sample_token']]].append([p['timestamp'],*p['translation'][:2],r['filename']])
    for s in scenes.values():
        t=tracks[s['name']]
        t.sort()
        if len(t)!=s['nbr_samples']:
            raise ValueError(s['name'])
    return tracks


def opportunity(t,xy):
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    d=cdist(xy,xy)
    i,j=np.where(((t[None,:]-t[:,None])>=8)&((arc[None,:]-arc[:,None])>=30))
    best=None
    for a,b in zip(i,j):
        if np.max(d[a,a:b+1])<12:
            continue
        if best is None or d[a,b]<best[0]:
            best=(d[a,b],a,b,arc[b]-arc[a])
    return best


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    cache=OUT/'tracks.json'
    if not cache.exists():
        tracks=collect()
        cache.write_text(json.dumps(tracks))
    tracks=json.loads(cache.read_text())
    results=[]
    for scene,tr in tracks.items():
        arr=np.array([r[:3] for r in tr])
        b=opportunity((arr[:,0]-arr[0,0])/1e6,arr[:,1:])
        if b:
            results.append((float(b[0]),scene,int(b[1]),int(b[2]),float(b[3])))
    results.sort()
    with (OUT/'opportunities.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['distance_m','scene','i','j','travel_m'])
        writer.writerows(results)
    print(len(tracks),sum(map(len,tracks.values())),len(results),sum(r[0]<=5 for r in results))
    print(*results[:10],sep='\n')


if __name__=='__main__':
    main()
