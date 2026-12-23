"""Read-only retrieval of partial V5.7 outputs. Never turn failures into empty detections.

    python -m v5.recover57 root@HOST PORT     # as for v5/launch57.py
"""
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp
from v5.ground57 import PROMPT, parse

ROOT = Path('artifacts/v57')


def audit(folder,tasks):
    settings = None
    counts, samples = Counter(), {}
    rows = []
    for i,task in enumerate(tasks):
        f = folder/f'{i:03d}.json'
        bad = f.with_suffix('.invalid')
        if f.is_file():
            obj = json.loads(f.read_text(encoding='utf8'))
            settings = settings or obj['settings']
            if (obj['task']!=task or obj['settings']!=settings or settings['prompt']!=PROMPT
                    or parse(obj['raw'])!=obj['boxes']):
                raise ValueError(f'Inconsistent metadata or boxes: {f}')
            status = 'valid'
        elif bad.is_file():
            f = bad
            raw = f.read_text(encoding='utf8')
            try:
                parse(raw)
                status = 'unexpectedly parseable'
            except json.JSONDecodeError:
                status = 'malformed JSON'
            except ValueError as e:
                status = str(e)
            samples.setdefault(status,dict(index=i,start=raw[:220],end=raw[-80:]))
        else:
            status = 'missing'
        counts[status] += 1
        rows.append(dict(index=i,status=status,sha256=hashlib.sha256(f.read_bytes()).hexdigest()
                         if f.is_file() else None))
    return dict(counts=dict(counts),samples=samples,records=rows)


def main(host,port):
    src = ROOT/'v57_gpu.zip'
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    if digest != '7c912ad8bd2ed781':
        raise ValueError('Local kit has changed')
    tasks = json.loads((ROOT/'pilot/tasks.json').read_text())
    if len(tasks)!=72:
        raise ValueError('Expected 72 tasks')
    dest = Path(mkdtemp(prefix='recovery_',dir=ROOT))
    print('Saving original files in',dest,flush=True)
    subprocess.run(['scp','-P',str(int(port)),'-r',f'{host}:/root/v57_{digest}/predictions',str(dest)],check=True)
    report = audit(dest/'predictions',tasks)
    (dest/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Counts:',report['counts'])
    for reason,sample in report['samples'].items():
        print(reason,json.dumps(sample))
    if report['counts'].get('missing'):
        raise SystemExit('Missing files. Keep the remote copy.')
    print('Saved 72 outputs. Audit only, no GPU inference.')


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
