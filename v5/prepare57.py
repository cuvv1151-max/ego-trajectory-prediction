"""Collect the V4 pilot and V5 repeat anchors with complete paired images."""
import hashlib
import json
import tarfile
from pathlib import Path
from v4.audit import CAMS
from v5.prepare56 import ROOT

OUT = Path('artifacts/v57')
KIT = OUT/'pilot'
BASE = Path('artifacts/v41')


def prepare():
    images = KIT/'images'
    images.mkdir(parents=True,exist_ok=True)
    rows = {r['sample_token']:r for r in map(json.loads,(BASE/'manifest.jsonl').read_text().splitlines())}
    pilot = json.loads(Path('artifacts/v43/pilot/tasks.json').read_text())
    tokens = list(dict.fromkeys(r['token'] for r in pilot))
    repeat = json.loads((ROOT/'repeat/input.json').read_text())
    by_name = {Path(r['files']['LIDAR_TOP']).name:t for t,r in rows.items()}
    tokens += [by_name[repeat['names'][i]] for i in (40,44,52,56,60,68)]
    assert len(set(tokens))==12
    need = {}
    tasks = []
    for token in tokens:
        r = rows[token]
        for c in CAMS:
            name = r['files'][c]
            dst = images/Path(name).name
            src = Path('artifacts/v42/cache')/dst.name
            if src.exists():
                dst.write_bytes(src.read_bytes())
            elif not dst.exists():
                need[name] = dst
            tasks.append(dict(token=token,camera=c,image='images/'+dst.name))
    if need:
        with tarfile.open(Path.home()/'Downloads/v1.0-trainval08_keyframes.tgz','r|*',bufsize=2**20) as tar:
            for m in tar:
                if m.name in need and m.isfile():
                    dest = need.pop(m.name)
                    tmp = dest.with_suffix('.part')
                    tmp.write_bytes(tar.extractfile(m).read())
                    tmp.replace(dest)
                    if not need:
                        break
    if need:
        raise ValueError(len(need))
    for task in tasks:
        task['sha256'] = hashlib.sha256((KIT/task['image']).read_bytes()).hexdigest()
    if [r['sha256'] for r in tasks[:36]] != [r['sha256'] for r in pilot]:
        raise ValueError('Pilot drift')
    (KIT/'tasks.json').write_text(json.dumps(tasks,indent=2))
    print(len(tasks),'views ready')


if __name__ == '__main__':
    prepare()
