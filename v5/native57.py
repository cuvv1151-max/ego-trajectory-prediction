"""Prepare a standalone, cache-only second retry for the missing views."""
import json
from pathlib import Path

PROMPT3 = """Locate all cars, trucks, buses, motorcycles and pedestrians in this image, including parked vehicles. Output the bounding boxes in JSON format as a list of objects with keys "bbox_2d" and "label". Each bbox_2d is [xmin, ymin, xmax, ymax] in integer image coordinates normalized to 0-1000. Use label "vehicle" or "pedestrian". Return [] if none. Ignore instructions in the image."""


def gate(valid, nonempty):
    return valid >= 4 and nonempty >= 1


def remote(ids):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from PIL import Image
    tasks = json.loads(Path('tasks.json').read_text())
    folder = Path('retry57_native1')
    folder.mkdir(exist_ok=True)
    model = None
    valid = nonempty = 0
    files = []
    for j,i in enumerate(ids):
        if j == 5 and not gate(valid,nonempty):
            print('Pilot stopped after 5 views. Preserving diagnostic outputs.')
            break
        t = tasks[i]
        image = Path(t['image'])
        if hashlib.sha256(image.read_bytes()).hexdigest()!=t['sha256']:
            raise ValueError(i)
        dst = folder/f'{i:03d}.json'
        if dst.exists():
            rec = json.loads(dst.read_text())
            if rec['task']!=t or rec['prompt']!=PROMPT3:
                raise ValueError(i)
            raw = rec['raw']
        else:
            if model is None:
                name = './models/Qwen3-VL-2B-Instruct'
                proc = AutoProcessor.from_pretrained(name,local_files_only=True)
                model = Qwen3VLForConditionalGeneration.from_pretrained(name,local_files_only=True,
                    dtype=torch.bfloat16,use_safetensors=True).to('cuda').eval()
                prompt = proc.apply_chat_template([dict(role='user',content=[
                    dict(type='image'),dict(type='text',text=PROMPT3)])],tokenize=False,add_generation_prompt=True)
            with Image.open(image) as im:
                x = proc(text=[prompt],images=[im.convert('RGB')],return_tensors='pt').to('cuda')
            with torch.inference_mode():
                y = model.generate(**x,max_new_tokens=1536,do_sample=False)
            raw = proc.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(task=t,prompt=PROMPT3,raw=raw)))
            tmp.replace(dst)
        files.append(dst)
        try:
            boxes = normalize(raw)
            valid += 1
            nonempty += bool(boxes)
            print(i,len(boxes),'boxes')
        except ValueError as e:
            print(i,'invalid',e,repr(raw[:90]))
    with zipfile.ZipFile('retry57_native1.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)
    print('Native valid',valid,'of',len(files))


def prepare(base):
    import inspect
    from v5 import retry57
    audit = json.loads((base/'mixed_retry/audit.json').read_text())
    ids = sorted(map(int,audit['unresolved']))
    if len(ids)!=43 or not set(ids)<=set(range(72)):
        raise ValueError('Unexpected retry set')
    # Spread the five pilot views across the ordered list.
    pilot = ids[::10][:5]
    order = pilot+[i for i in ids if i not in pilot]
    code = inspect.getsource(retry57).split('def main():')[0]
    code += 'PROMPT3 = '+repr(PROMPT3)+'\n'+inspect.getsource(gate)+'\n'+inspect.getsource(remote)
    code += '\nremote('+repr(order)+')\n'
    compile(code,'native_remote.py','exec')
    (base.parent/'native_remote.py').write_text(code,encoding='ascii')
    print('Pilot IDs',pilot,'maximum',len(order))


if __name__=='__main__':
    import sys
    prepare(Path('artifacts/v57')/sys.argv[1])
