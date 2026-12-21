"""Frozen COCO baseline. Input is image-only. Preserve full resolution masks separately."""
import os
import json
import sys
from pathlib import Path
import hashlib
import numpy as np

BASE = Path('artifacts/v44a')
KIT = Path('artifacts/v57/pilot')
CLASSES = {0:'person',2:'car',3:'motorcycle',5:'bus',7:'truck'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(weight):
    if not weight.is_file():
        raise FileNotFoundError(weight)
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_CONFIG_DIR']=str(BASE.resolve()/'config')
    import ultralytics
    import torch
    torch.set_num_threads(4)
    model = ultralytics.YOLO(str(weight))
    if model.task not in ('detect','segment') or any(model.names[k]!=v for k,v in CLASSES.items()):
        raise ValueError('Expected COCO detector or segmenter')
    tasks = json.loads((KIT/'tasks.json').read_text())
    if len(tasks)!=72 or len({(t['token'],t['camera']) for t in tasks})!=72:
        raise ValueError('Expected 72 views')
    config = dict(device='cpu',imgsz=640,conf=.25,iou=.7,classes=list(CLASSES),retina_masks=True)
    out = BASE/model.task
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for i,t in enumerate(tasks):
        image = KIT/t['image']
        if digest(image)!=t['sha256']:
            raise ValueError(i)
        result = model.predict(str(image),save=False,verbose=False,**config)[0]
        h,w = result.orig_shape
        boxes = []
        for xy,c,p in zip(result.boxes.xyxy.tolist(),result.boxes.cls.tolist(),result.boxes.conf.tolist()):
            x,y,r,b = xy
            if not (0<=x<r<=w and 0<=y<b<=h and config['conf']<=p<=1):
                raise ValueError(i)
            boxes.append(dict(category=CLASSES[int(c)],score=p,xyxy=xy))
        if model.task=='segment' and boxes:
            masks = result.masks.data.cpu().numpy().astype(bool)
            if masks.shape!=(len(boxes),h,w):
                raise ValueError('Mask mismatch')
            np.savez_compressed(out/f'{i:03}.npz',masks=masks)
        rows.append(dict(task=t,size=[w,h],boxes=boxes))
        if (i+1)%12==0:
            print(i+1,'views',sum(len(row['boxes']) for row in rows),'boxes',flush=True)
    data = dict(weights=weight.name,sha256=digest(weight),task=model.task,config=config,
                ultralytics=ultralytics.__version__,torch=torch.__version__,rows=rows)
    (out/'predictions.json').write_text(json.dumps(data,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
