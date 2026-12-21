"""Extract only consecutive LIDAR_TOP scans for one scene and stage reference poses separately."""
import argparse
import json
import tarfile
from pathlib import Path

from v4.subset import rows


def prepare(meta, archive, scene, out):
    info, = [s for s in rows(meta/'scene.json') if s['name']==scene]
    samples = {s['token'] for s in rows(meta/'sample.json') if s['scene_token']==info['token']}
    if len(samples) != info['nbr_samples']:
        raise ValueError('Incomplete sample table')
    scans = sorted((r for r in rows(meta/'sample_data.json')
                    if r['sample_token'] in samples and r['filename'].startswith(
                        ('samples/LIDAR_TOP/', 'sweeps/LIDAR_TOP/'))),key=lambda r:r['timestamp'])
    first = next(i for i,r in enumerate(scans) if r['is_key_frame'])
    scans = scans[first:]
    if {r['sample_token'] for r in scans if r['is_key_frame']} != samples:
        raise ValueError('Missing keyframe')
    for a,b in zip(scans,scans[1:]):
        if a['next'] != b['token'] or b['prev'] != a['token'] or b['timestamp'] <= a['timestamp']:
            raise ValueError(('Discontinuous LiDAR stream',a,b))
    times = [r['timestamp'] for r in scans]
    print('Largest intervals (us)',sorted([b-a for a,b in zip(times,times[1:])])[-8:])
    print(scene,len(scans),'scans',len(samples),'keyframes',(times[-1]-times[0])/1e6,'s',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    folder = out/'scans'
    folder.mkdir(exist_ok=True)
    need = {r['filename'] for r in scans if not (folder/Path(r['filename']).name).exists()}
    if need:
        with tarfile.open(archive,'r|*',bufsize=2**20) as tar:
            for member in tar:
                if member.name not in need or not member.isfile():
                    continue
                if member.size < 20 or member.size % 20:
                    raise ValueError(member.name)
                path = folder/Path(member.name).name
                tmp = path.with_suffix('.part')
                tmp.write_bytes(tar.extractfile(member).read())
                tmp.replace(path)
                need.remove(member.name)
                if len(need)%50==0:
                    print(len(need),'remaining',flush=True)
                if not need:
                    break
        if need:
            raise ValueError(f'{len(need)} missing scans in archive')
    cal_id, = {r['calibrated_sensor_token'] for r in scans}
    cal, = [r for r in rows(meta/'calibrated_sensor.json') if r['token']==cal_id]
    tokens = {r['ego_pose_token'] for r in scans}
    poses = {r['token']:r for r in rows(meta/'ego_pose.json') if r['token'] in tokens}
    reference = [poses[r['ego_pose_token']] for r in scans]
    if times != [p['timestamp'] for p in reference]:
        raise ValueError('Timestamp mismatch')
    (out/'reference.json').write_text(json.dumps(reference))
    (out/'input.json').write_text(json.dumps(dict(scene=scene,calibration=cal,times=times,
        names=[Path(r['filename']).name for r in scans],keyframes=[r['is_key_frame'] for r in scans])))
    print('Ready',out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--meta',type=Path,default=Path('artifacts/v41/meta'))
    p.add_argument('--archive',type=Path,default=Path('E:/nuscene/v1.0-trainval01_blobs_lidar.tgz'))
    p.add_argument('--scene',default='scene-0001')
    p.add_argument('--out',type=Path,default=Path('artifacts/v51'))
    a=p.parse_args()
    prepare(a.meta,a.archive,a.scene,a.out/a.scene)

