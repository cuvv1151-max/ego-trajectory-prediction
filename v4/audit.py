"""V4.1 keyframe pairing, camera geometry checks and local preview."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CAMS = ['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
LIDAR = 'LIDAR_TOP'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def transform(row):
    q = np.asarray(row['rotation'], float)
    t = np.asarray(row['translation'], float)
    check(t.shape == (3,) and np.isfinite(t).all() and abs(np.linalg.norm(q)-1)<1e-5, row.get('token'))
    w,x,y,z = q / np.linalg.norm(q)
    mat = np.eye(4)
    mat[:3,3] = t
    mat[:3,:3] = [
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    return mat


def project(points, lidar_world, camera_world, K, size):
    rel = np.linalg.solve(camera_world, lidar_world)
    xyz = points @ rel[:3,:3].T + rel[:3,3]
    xyz = xyz[xyz[:,2] > 1]
    pixels = xyz @ K.T
    uv = pixels[:,:2] / pixels[:,2,None]
    keep = ((uv >= 0) & (uv < size)).all(axis=1)
    return uv[keep], xyz[keep,2]


def audit(root):
    def table(name):
        return {r['token']:r for r in json.loads((root/'meta'/(name+'.json')).read_text())}
    sensors, cal, samples, scenes = map(table, ['sensor','calibrated_sensor','sample','scene'])
    subset, poses = json.loads((root/'subset.json').read_text())
    available = set((root/'index.txt').read_text().splitlines())
    expected = set()
    groups = {}
    offsets = {c:[] for c in CAMS}
    manifest = []
    used = set()
    for token, records in sorted(subset.items()):
        scene = scenes[samples[token]['scene_token']]['name']
        groups[scene] = groups.get(scene,0)+1
        frames = {}
        for r in records:
            name = r['filename']
            cs = cal[r['calibrated_sensor_token']]
            channel = sensors[cs['sensor_token']]['channel']
            check(name.startswith('samples/'+channel+'/') and name not in expected and channel not in frames, name)
            expected.add(name)
            used.add(cs['token'])
            pose = poses[r['ego_pose_token']]
            check(pose['timestamp']==r['timestamp'] and r['sample_token']==token, name)
            world = transform(pose) @ transform(cs)
            if channel in CAMS:
                K = np.array(cs['camera_intrinsic'])
                check(K.shape==(3,3) and np.isfinite(K).all() and min(K[0,0],K[1,1])>0
                      and 0<K[0,2]<r['width'] and 0<K[1,2]<r['height'] and np.allclose(K[2],[0,0,1]),name)
            frames[channel] = (r,world)
        check(set(frames)==set(CAMS+[LIDAR]),token)
        dt = {c:frames[c][0]['timestamp']-frames[LIDAR][0]['timestamp'] for c in CAMS}
        for c in CAMS:
            offsets[c].append(abs(dt[c])/1000)
        manifest.append(dict(scene=scene, sample_token=token, lidar_us=frames[LIDAR][0]['timestamp'],
                             camera_minus_lidar_us=dt, files={c:r['filename'] for c,(r,_) in frames.items()}))
        if token == min(subset):
            demo = frames
    check(expected==available, f'missing {len(expected-available)}, extra {len(available-expected)}')
    manifest.sort(key=lambda a:(a['scene'],a['lidar_us']))
    (root/'manifest.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in manifest))
    stats = dict(samples=len(subset), scenes=len(groups), members=len(expected), calibrations=len(used),
                 poses=len(poses), complete_scenes=sum(groups[s['name']]==s['nbr_samples'] for s in scenes.values() if s['name'] in groups),
                 abs_dt_ms_p50_p95_max={c:np.percentile(v,[50,95,100]).round(3).tolist() for c,v in offsets.items()})
    stats['preview'] = preview(root, demo, cal)
    print(json.dumps(stats,indent=2))
    (root/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')


def preview(root, frames, cal):
    lidar, origin = frames[LIDAR]
    points = np.fromfile(root/Path(lidar['filename']).name, dtype='<f4').reshape(-1,5)[:,:3]
    check(len(points) and np.isfinite(points).all(),'bad lidar')
    sheet = Image.new('RGB',(1440,540))
    stats = {'points':len(points)}
    for i,c in enumerate(CAMS):
        r, camera = frames[c]
        image = Image.open(root/Path(r['filename']).name).convert('RGB')
        check(image.size==(r['width'],r['height']),c)
        K = np.array(cal[r['calibrated_sensor_token']]['camera_intrinsic'])
        uv,z = project(points,origin,camera,K,image.size)
        stats[c] = len(z)
        check(len(z)>0,c)
        draw = ImageDraw.Draw(image)
        for (x,y),d in zip(uv,z):
            v = int(min(d/45,1)*255)
            draw.ellipse((x-2,y-2,x+2,y+2),fill=(255-v,180,v))
        tile = image.resize((480,270))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0,0,185,22),fill='black')
        draw.text((6,4),f'{c}   {len(z)} pts',fill='white')
        sheet.paste(tile,(i%3*480,i//3*270))
    sheet.save(root/'projection.jpg',quality=94)
    return stats


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
