"""Systematic sampling of part 08. Keep reference positions outside retrieval."""
import json
import tarfile
from pathlib import Path
from v5.audit54 import OUT, META

PART=Path('artifacts/v41')


def prepare(downloads):
    archive=downloads/'v1.0-trainval08_keyframes.tgz'
    with tarfile.open(downloads/'v1.0-trainval_meta.tgz','r:gz') as tar:
        logs={r['logfile']:r['location'] for r in json.load(tar.extractfile('v1.0-trainval/log.json'))}
    tracks=json.loads((OUT/'tracks.json').read_text())
    files=set((PART/'index.txt').read_text().splitlines())
    subset,poses=json.loads((PART/'subset.json').read_text())
    cal={r['token']:r for r in json.loads((META/'calibrated_sensor.json').read_text())}
    lidar={r['filename']:r for group in subset.values() for r in group if r['filename'].startswith('samples/LIDAR_TOP/')}
    inputs=[]
    truth={}
    for scene,track in sorted(tracks.items()):
        if track[0][3] not in files:
            continue
        for t,x,y,name in track[::4]:
            log=Path(name).name.split('__')[0]
            row=lidar[name]
            pose=poses[row['ego_pose_token']]
            if pose['timestamp']!=t or pose['translation'][:2]!=[x,y]:
                raise ValueError(name)
            inputs.append(dict(scene=scene,log=log,location=logs[log],time=t,name=name,
                               calibration=cal[row['calibrated_sensor_token']]))
            truth[name]=pose
    inputs.sort(key=lambda r:r['time'])
    folder=OUT/'clouds'
    folder.mkdir(exist_ok=True)
    need={r['name'] for r in inputs if not (folder/Path(r['name']).name).exists()}
    if need:
        with tarfile.open(archive,'r|*',bufsize=2**20) as tar:
            for m in tar:
                if m.name not in need:
                    continue
                if not m.isfile() or not m.size or m.size%20:
                    raise ValueError(m.name)
                dest=folder/Path(m.name).name
                tmp=dest.with_suffix('.part')
                tmp.write_bytes(tar.extractfile(m).read())
                tmp.replace(dest)
                need.remove(m.name)
                if len(need)%200==0:
                    print(len(need),'remaining',flush=True)
                if not need:
                    break
    if need:
        raise ValueError(len(need))
    (OUT/'queries.json').write_text(json.dumps(inputs))
    (OUT/'reference.json').write_text(json.dumps(truth))
    print('Ready',len(inputs))


if __name__=='__main__':
    prepare(Path.home()/'Downloads')
