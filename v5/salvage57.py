"""Validate recovered records and evaluate only interpretable views."""
import argparse
import json
import zipfile
from collections import Counter
from v5.retry57 import normalize,PROMPT2
from v5.recover57 import ROOT,audit
from v5.fusion57 import evaluate57


def main():
    p = argparse.ArgumentParser()
    p.add_argument('recovery')
    p.add_argument('--retry')
    p.add_argument('--native')
    args = p.parse_args()
    if args.native and not args.retry:
        p.error('--native needs --retry')
    base = ROOT/args.recovery
    tasks = json.loads((ROOT/'pilot/tasks.json').read_text())
    src = base/'predictions'
    first = audit(src,tasks)
    if first['records']!=json.loads((base/'audit.json').read_text())['records'] or first['counts'].get('missing'):
        raise ValueError('Incomplete or changed original')
    results,missing,changed = {},{},[]
    for i,t in enumerate(tasks):
        f = src/f'{i:03d}.json'
        rec = json.loads(f.read_text()) if f.exists() else None
        raw = rec['raw'] if rec else f.with_suffix('.invalid').read_text(encoding='utf8')
        try:
            results[i] = normalize(raw)
            if rec and results[i]!=rec['boxes']:
                changed.append(i)
        except json.JSONDecodeError:
            missing[i] = 'malformed'
        except ValueError as e:
            missing[i] = str(e)
    print('Original reparsed',len(results),'changed',changed,'missing',Counter(missing.values()))
    retry_ids = list(missing)
    if args.retry:
        with zipfile.ZipFile(args.retry) as z:
            if sorted(z.namelist())!=[f'{i:03d}.json' for i in retry_ids]:
                raise ValueError('Retry set mismatch')
            for i in retry_ids:
                r = json.loads(z.read(f'{i:03d}.json'))
                if r['task']!=tasks[i] or r['prompt']!=PROMPT2:
                    raise ValueError(i)
                try:
                    results[i] = normalize(r['raw'],True)
                    del missing[i]
                except ValueError as e:
                    missing[i] = str(e)
    name = 'mixed_retry' if args.retry else 'original_reparsed'
    if args.native:
        from v5.native57 import PROMPT3,gate
        ids = sorted(missing)
        pilot = ids[::10][:5]
        with zipfile.ZipFile(args.native) as z:
            names = sorted(z.namelist())
            if names not in [[f'{i:03d}.json' for i in group] for group in (pilot,ids)]:
                raise ValueError('Native retry set mismatch')
            for n in names:
                i = int(n[:3])
                rec = json.loads(z.read(n))
                if rec['task']!=tasks[i] or rec['prompt']!=PROMPT3:
                    raise ValueError(i)
                try:
                    results[i] = normalize(rec['raw'])
                    del missing[i]
                except ValueError as e:
                    missing[i] = str(e)
            passed = gate(sum(i in results for i in pilot),sum(bool(results.get(i)) for i in pilot))
            if passed != (len(names)==len(ids)):
                raise ValueError('Pilot gate mismatch')
        name = 'native_retry'
    dest = base/name
    dest.mkdir(exist_ok=True)
    (dest/'audit.json').write_text(json.dumps(dict(results=results,unresolved=missing,
        corrected_indices=changed,retry_ids=retry_ids if args.retry else []),indent=2))
    print('Usable views',len(results),'unresolved',len(missing))
    for near in (False,True):
        evaluate57(tasks,results,dest/('near' if near else 'median'),near)


if __name__=='__main__':
    main()
