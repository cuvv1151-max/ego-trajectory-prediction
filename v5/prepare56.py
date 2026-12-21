"""Extract complete part 08 keyframe paths and audit same-log continuity."""
import json
import tarfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from v5.audit54 import OUT, opportunity
from v5.prepare54 import PART, META

ROOT = Path('artifacts/v56')
PATHS = {'prior':range(767,770), 'repeat':range(803,807), 'long':range(884,894)}
MAX_GAP = 650000


def segments(tracks):
    logs = defaultdict(list)
    for scene, rows in tracks.items():
        log, = {r[3].split('__')[0] for r in rows}
        logs[log].append((rows[0][0],scene))
    for log, pairs in logs.items():
        run = []
        for t, s in sorted(pairs):
            if run and not 0 < t-tracks[run[-1]][-1][0] <= MAX_GAP:
                yield run
                run = []
            run.append(s)
        yield run


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    tracks = json.loads((OUT/'tracks.json').read_text())
    runs = list(segments(tracks))
    subset, poses = json.loads((PART/'subset.json').read_text())
    lidar = {r['filename']:r for group in subset.values() for r in group
             if r['filename'].startswith('samples/LIDAR_TOP/')}
    cal = {r['token']:r for r in json.loads((META/'calibrated_sensor.json').read_text())}
    need = {}
    for label, numbers in PATHS.items():
        scenes = [f'scene-{n:04d}' for n in numbers]
        if not any(run[:len(scenes)]==scenes for run in runs):
            raise ValueError(scenes)
        frames = [r for s in scenes for r in tracks[s]]
        times = [r[0] for r in frames]
        files = [r[3] for r in frames]
        refs = [poses[lidar[f]['ego_pose_token']] for f in files]
        cids = [lidar[f]['calibrated_sensor_token'] for f in files]
        if (times != [r['timestamp'] for r in refs] or min(np.diff(times))<=0
                or max(np.diff(times))>MAX_GAP):
            raise ValueError(label)
        path = ROOT/label
        (path/'scans').mkdir(exist_ok=True,parents=True)
        names = [Path(f).name for f in files]
        for f,n in zip(files,names):
            dest = path/'scans'/n
            if not dest.exists():
                need[f] = dest
        (path/'input.json').write_text(json.dumps(dict(scenes=scenes,times=times,
                     names=names,calibrations=[cal[c] for c in cids])))
        (path/'reference.json').write_text(json.dumps(refs))
        print(label,len(times),max(np.diff(times)),flush=True)
    if need:
        with tarfile.open(Path.home()/'Downloads/v1.0-trainval08_keyframes.tgz','r|*',bufsize=2**20) as tar:
            for m in tar:
                if m.name not in need:
                    continue
                dest = need.pop(m.name)
                if not m.isfile() or not m.size or m.size%20:
                    raise ValueError(m.name)
                tmp = dest.with_suffix('.part')
                tmp.write_bytes(tar.extractfile(m).read())
                tmp.replace(dest)
                if not need:
                    break
    if need:
        raise ValueError(len(need))
    audit = []
    for run in runs:
        a = np.array([r[:3] for s in run for r in tracks[s]])
        b = opportunity((a[:,0]-a[0,0])/1e6,a[:,1:])
        audit.append(dict(scenes=run,frames=len(a),nearest_m=None if b is None else float(b[0])))
    (ROOT/'audit.json').write_text(json.dumps(audit))
    print(len(runs),'runs',sum(r['nearest_m'] is not None and r['nearest_m']<=5 for r in audit),'loops')


if __name__ == '__main__':
    prepare()

