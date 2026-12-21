"""Keep reference annotations local for evaluation only."""
import json
import tarfile
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from v4.subset import rows
from v5.prepare57 import OUT, KIT


def main():
    tokens = {r['token'] for r in json.loads((KIT/'tasks.json').read_text())}
    files = ['instance','category','sample_annotation']
    with TemporaryDirectory(dir=OUT) as d:
        with tarfile.open(Path.home()/'Downloads/v1.0-trainval_meta.tgz','r|*',bufsize=2**20) as tar:
            for m in tar:
                if m.name in ['v1.0-trainval/'+f+'.json' for f in files]:
                    with (Path(d)/Path(m.name).name).open('wb') as f:
                        shutil.copyfileobj(tar.extractfile(m),f)
        cats = {r['token']:r['name'] for r in rows(Path(d)/'category.json')}
        cls = {r['token']:cats[r['category_token']] for r in rows(Path(d)/'instance.json')}
        ref = {t:[] for t in tokens}
        for a in rows(Path(d)/'sample_annotation.json'):
            if a['sample_token'] in tokens:
                name = cls[a['instance_token']]
                if name.startswith(('vehicle.','human.pedestrian.')):
                    ref[a['sample_token']].append(dict(category=name,translation=a['translation'],
                        rotation=a['rotation'],size=a['size'],count=a['num_lidar_pts']))
    (OUT/'reference.json').write_text(json.dumps(ref))
    print(sum(map(len,ref.values())),'reference boxes')


if __name__=='__main__':
    main()
