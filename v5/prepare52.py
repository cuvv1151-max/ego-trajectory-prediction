"""Single pass through part 01 for V5.2. Never change V5.1 caches."""
import json
import tarfile
from pathlib import Path
from v4.subset import rows

ROOT = Path('artifacts/v52')
SCENES = ('scene-0003','scene-0007','scene-0014','scene-0021')


def prepare(meta, archive, out):
    info = {s['token']:s for s in rows(meta/'scene.json') if s['name'] in SCENES}
    if len(info)!=len(SCENES) or len({s['log_token'] for s in info.values()})!=len(info):
        raise ValueError('Expected distinct logs')
    samples = {s['token']:info[s['scene_token']]['name'] for s in rows(meta/'sample.json') if s['scene_token'] in info}
    by_scene = {s:[] for s in SCENES}
    for r in rows(meta/'sample_data.json'):
        if r['sample_token'] in samples and r['filename'].startswith(('samples/LIDAR_TOP/','sweeps/LIDAR_TOP/')):
            by_scene[samples[r['sample_token']]].append(r)
    need = {}
    for s in info.values():
        name=s['name']
        scans=by_scene[name]
        scans.sort(key=lambda r:r['timestamp'])
        del scans[:next(i for i,r in enumerate(scans) if r['is_key_frame'])]
        if len({r['sample_token'] for r in scans if r['is_key_frame']})!=s['nbr_samples']:
            raise ValueError(name)
        for a,b in zip(scans,scans[1:]):
            if a['next']!=b['token'] or b['prev']!=a['token'] or b['timestamp']<=a['timestamp']:
                raise ValueError('Broken links '+name)
        folder=out/name/'scans'
        folder.mkdir(parents=True,exist_ok=True)
        for r in scans:
            dest=folder/Path(r['filename']).name
            if not dest.exists():
                need[r['filename']]=dest
        print(name,len(scans),flush=True)
    if need:
        with tarfile.open(archive,'r|*',bufsize=2**20) as tar:
            for m in tar:
                if m.name not in need or not m.isfile():
                    continue
                if not m.size or m.size%20:
                    raise ValueError(m.name)
                path=need.pop(m.name)
                tmp=path.with_suffix('.part')
                tmp.write_bytes(tar.extractfile(m).read())
                tmp.replace(path)
                if len(need)%100==0:
                    print(len(need),'remaining',flush=True)
                if not need:
                    break
    if need:
        raise ValueError(f'{len(need)} files missing')
    tokens={r['ego_pose_token'] for scans in by_scene.values() for r in scans}
    poses={r['token']:r for r in rows(meta/'ego_pose.json') if r['token'] in tokens}
    cal={r['token']:r for r in rows(meta/'calibrated_sensor.json')}
    for name,scans in by_scene.items():
        cid,={r['calibrated_sensor_token'] for r in scans}
        ref=[poses[r['ego_pose_token']] for r in scans]
        times=[r['timestamp'] for r in scans]
        if times!=[r['timestamp'] for r in ref]:
            raise ValueError('Timestamp mismatch')
        inp=dict(scene=name,calibration=cal[cid],times=times,names=[Path(r['filename']).name for r in scans],
                 keyframes=[r['is_key_frame'] for r in scans])
        (out/name/'reference.json').write_text(json.dumps(ref))
        (out/name/'input.json').write_text(json.dumps(inp))
        print('Ready',name,flush=True)


if __name__=='__main__':
    prepare(Path('artifacts/v41/meta'),Path('E:/nuscene/v1.0-trainval01_blobs_lidar.tgz'),ROOT)
