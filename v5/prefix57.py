"""Exploratory sensitivity only. Never changes accepted view status."""
import json
import sys
import zipfile
from pathlib import Path
from v5.retry57 import normalize
from v5.native57 import PROMPT3
from v5.fusion57 import KIT,evaluate57
from v5.coverage57 import report


def prefix(raw):
    text = raw.strip().removeprefix('```json').strip()
    if not text.startswith('[') or text.endswith(('```',']')):
        return []
    text = text[1:].lstrip()
    items = []
    while text.startswith('{'):
        try:
            _,end = json.JSONDecoder().raw_decode(text)
        except ValueError:
            break
        try:
            boxes = normalize('['+text[:end]+']')
        except ValueError:
            return []
        items.extend(boxes)
        text = text[end:].lstrip()
        if not text.startswith(','):
            break
        text = text[1:].lstrip()
    if text and not text.startswith('{'):
        return []
    if len(items)<4 or not items[-1]==items[-2]==items[-3]:
        return []
    unique = []
    for b in items:
        if b not in unique:
            unique.append(b)
    return unique


def main(base):
    tasks = json.loads((KIT/'tasks.json').read_text())
    audit = json.loads((base/'native_retry/audit.json').read_text())
    results = {int(k):v for k,v in audit['results'].items()}
    extra = {}
    with zipfile.ZipFile(base.parent/'retry57_native1.zip') as z:
        for i in sorted(map(int,audit['unresolved'])):
            name = f'{i:03d}.json'
            if name in z.namelist():
                r = json.loads(z.read(name))
                if r['task']!=tasks[i] or r['prompt']!=PROMPT3:
                    raise ValueError(i)
                raw = r['raw']
            else:
                raw = (base/'predictions'/f'{i:03d}.invalid').read_text(encoding='utf8')
            boxes = prefix(raw)
            if boxes:
                extra[i] = boxes
    print('Diagnostic partial views only', {i:len(b) for i,b in extra.items()})
    folder = base/'prefix_diagnostic'
    folder.mkdir(exist_ok=True)
    (folder/'partial_only.json').write_text(json.dumps(extra,indent=2))
    evaluate57(tasks,results|extra,folder/'median',False)
    report(folder)


if __name__=='__main__':
    main(Path(sys.argv[1]))
