"""Build a self-contained, offline six-camera LiDAR viewer from V4.1."""
import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from v4.audit import CAMS, LIDAR, check, transform


def choose(root, scene, count):
    records = [json.loads(line) for line in (root/'manifest.jsonl').read_text().splitlines()]
    rows = sorted((r for r in records if r['scene'] == scene), key=lambda r:r['lidar_us'])
    check(1 <= count <= len(rows), 'Check scene name and frame count')
    return [rows[i] for i in np.linspace(0, len(rows)-1, count).round().astype(int)]


def cache(rows, archive, dest):
    dest.mkdir(exist_ok=True, parents=True)
    missing = {name for row in rows for name in row['files'].values()
               if not (dest/Path(name).name).is_file()}
    if not missing:
        return
    with tarfile.open(archive, 'r|*', bufsize=1024*1024) as tar:
        for member in tar:
            if member.name in missing and member.isfile():
                path = dest/Path(member.name).name
                tmp = path.with_suffix('.part')
                tmp.write_bytes(tar.extractfile(member).read())
                tmp.replace(path)
                missing.remove(member.name)
                if not missing:
                    break
    check(not missing, str(len(missing))+' missing files')


def pixels(xyz, camera_in_ego, K, size):
    inv = np.linalg.inv(camera_in_ego)
    camera = xyz @ inv[:3,:3].T + inv[:3,3]
    ids = np.flatnonzero(camera[:,2] > 1)
    uvw = camera[ids] @ K.T
    uv = uvw[:,:2] / uvw[:,2,None]
    keep = ((uv >= 0) & (uv < size)).all(axis=1)
    return np.column_stack((ids[keep], np.floor(uv[keep]))).astype(int)


def frame(row, subset, poses, cal, dest):
    records = {r['filename']:r for r in subset[row['sample_token']]}

    def read(channel):
        name = row['files'][channel]
        r = records[name]
        cs = cal[r['calibrated_sensor_token']]
        return dest/Path(name).name, cs, transform(poses[r['ego_pose_token']])

    path, cs, ego = read(LIDAR)
    cloud = np.fromfile(path, '<f4').reshape(-1,5)[:,:3]
    check(len(cloud) and np.isfinite(cloud).all(), path)
    lidar = transform(cs)
    xyz = cloud @ lidar[:3,:3].T + lidar[:3,3]
    views = []
    for channel in CAMS:
        path, cs, pose = read(channel)
        matrix = np.linalg.solve(ego, pose @ transform(cs))
        with Image.open(path) as image:
            image.load()
            uv = pixels(xyz, matrix, np.array(cs['camera_intrinsic']), image.size)
            check(len(uv), channel)
            buf = io.BytesIO()
            image.thumbnail((960,540), Image.Resampling.LANCZOS)
            image.save(buf, 'JPEG', quality=89)
        r = records[row['files'][channel]]
        views.append(dict(jpg=base64.b64encode(buf.getvalue()).decode(),
                          dt=row['camera_minus_lidar_us'][channel]/1000,
                          w=r['width'], h=r['height'], uv=uv.tolist()))
    return dict(t=row['lidar_us'], token=row['sample_token'], views=views,
                xyz=np.rint(xyz*100).astype(int).tolist())


def build(root, dest, rows):
    subset, poses = json.loads((root/'subset.json').read_text())
    cal = {c['token']:c for c in json.loads((root/'meta/calibrated_sensor.json').read_text())}
    frames = [frame(r,subset,poses,cal,dest/'cache') for r in rows]
    data = dict(scene=rows[0]['scene'], frames=frames)
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    payload = json.dumps(data, separators=(',',':')).replace('<',r'\u003c')
    (dest/'v42.html').write_text(template.replace('/*DATA*/null',payload),encoding='utf8')
    stats = [dict(token=f['token'], lidar_us=f['t'], points=len(f['xyz']),
                  projected={c:len(v['uv']) for c,v in zip(CAMS,f['views'])}) for f in frames]
    (dest/'v42.json').write_text(json.dumps(stats,indent=2))
    print(len(stats), 'frames,',sum(s['points'] for s in stats),'points')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene',default='scene-0821')
    parser.add_argument('--count',type=int,default=6)
    parser.add_argument('--archive',type=Path,default=Path.home()/'Downloads/v1.0-trainval08_keyframes.tgz')
    parser.add_argument('--root',type=Path,default=Path('artifacts/v41'))
    parser.add_argument('--out',type=Path,default=Path('artifacts/v42'))
    args = parser.parse_args()
    selected = choose(args.root,args.scene,args.count)
    cache(selected,args.archive,args.out/'cache')
    build(args.root,args.out,selected)
