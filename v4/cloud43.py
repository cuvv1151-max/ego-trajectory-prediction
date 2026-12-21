"""Run V4.3 from the private V5.7 cache. Only code and image metadata leave the PC."""
import argparse
import inspect
import json
import subprocess
from pathlib import Path
from v4 import vlm, v43b

ROOT = Path('artifacts/v43/pilot')
LABELS = Path('artifacts/v43b/labels.json')
MODEL = './models/Qwen3-VL-2B-Instruct'
TAG = 'V43_RECORD '


def prepare():
    tasks,key = v43b.manifest(ROOT)
    answers = v43b.validate(v43b.read(LABELS),tasks,key)
    if len(tasks)!=36 or any(set(a)!=set(vlm.FIELDS) for a in answers.values()):
        raise ValueError('Incomplete tasks or labels')
    vlm.run(ROOT,tasks,MODEL,'cuda',check_only=True)
    code = inspect.getsource(vlm).split("if __name__ ==")[0]
    run_id = vlm.digest((key+code).encode())[:16]
    code += '\ntasks = '+repr(tasks)+'\nroot = Path("semantic43_'+run_id+'")\n'
    code += '''
root.mkdir(exist_ok=True)
images = Path("images").resolve(strict=True)
if not (root/"images").exists():
    (root/"images").symlink_to(images, target_is_directory=True)
if (root/"images").resolve()!=images:
    raise ValueError("Unexpected image path")
try:
    run(root,tasks,"./models/Qwen3-VL-2B-Instruct","cuda")
except ValueError as exc:
    if not str(exc).endswith("invalid outputs. Inspect .invalid files."):
        raise
    print(exc)
for path in sorted((root/"predictions").iterdir()):
    if path.suffix in (".json",".invalid"):
        print("V43_RECORD "+json.dumps(json.loads(path.read_text(encoding="utf8"),object_pairs_hook=unique)))
'''
    compile(code,'remote43.py','exec')
    return tasks,code.encode(),ROOT.parent/('semantic43_'+run_id)


def save(line,tasks,folder):
    rec = json.loads(line[len(TAG):],object_pairs_hook=vlm.unique)
    t,s = rec['input'],rec['settings']
    if (t not in tasks or s['model']!=MODEL or s['device']!='cuda'
            or s['prompt_sha256']!=vlm.digest(vlm.PROMPT.encode())):
        raise ValueError('Unexpected task or model settings')
    try:
        result = vlm.parse(rec['raw'])
    except ValueError:
        if 'result' in rec or 'error' not in rec:
            raise ValueError('Invalid prediction record')
        suffix = '.invalid'
    else:
        if result!=rec['result']:
            raise ValueError('Parsed result mismatch')
        suffix = '.json'
    name = vlm.digest(json.dumps([t,s],sort_keys=True).encode())
    dst = folder/(name+suffix)
    if dst.exists():
        if v43b.read(dst)!=rec:
            raise ValueError('Conflicting previous response')
        return
    tmp = dst.with_suffix('.partial')
    tmp.write_text(json.dumps(rec,ensure_ascii=False),encoding='utf8')
    tmp.replace(dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host')
    p.add_argument('--port',type=int)
    a = p.parse_args()
    tasks,code,out = prepare()
    print('Verified 252 human judgments. Local output:',out,flush=True)
    if not a.host:
        return
    if a.host.startswith('-') or not a.port:
        p.error('Specify host and port')
    folder = out/'predictions'
    folder.mkdir(parents=True,exist_ok=True)
    if len(v43b.load_predictions(folder,tasks)[0])!=len(tasks):
        cmd = ['ssh','-T','-p',str(a.port),a.host,
               'cd /root/v57_7c912ad8bd2ed781 && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 env/bin/python -u -']
        script = out/'remote43.py'
        script.write_bytes(code)
        with script.open('rb') as f, subprocess.Popen(cmd,stdin=f,stdout=subprocess.PIPE) as proc:
            for data in proc.stdout:
                if data.startswith(TAG.encode()):
                    save(data.decode(),tasks,folder)
                else:
                    print(data.decode(errors='replace').rstrip(),flush=True)
            if proc.wait():
                raise SystemExit('SSH or inference failed. Keep cached files.')
    summary = v43b.evaluate(ROOT,out,LABELS,folder)
    print('Valid / Invalid / Missing:',summary['valid_images'],summary['invalid_images'],summary['missing_images'])
    if not summary['complete']:
        raise SystemExit('Partial results saved. Inspect before retrying.')


if __name__=='__main__':
    main()
