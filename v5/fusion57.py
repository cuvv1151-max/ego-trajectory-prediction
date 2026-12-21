"""Ground visual boxes in LiDAR. References only score finished point masks."""
import argparse
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from v4.audit import transform
from v5.odometry import apply
from v5.prepare57 import OUT,KIT
from v5.ground57 import PROMPT,parse


def masks(uv,z,size,boxes,foreground=False):
    flags = np.zeros(len(z),np.uint8)
    for b in boxes:
        lo,hi = np.reshape(b['bbox_2d'],(2,2))*size/1000
        inside = ((uv>=lo)&(uv<hi)).all(axis=1)
        core = inside & (np.abs((uv-lo)/(hi-lo)-.5)<=.3).all(axis=1)
        if core.sum()<3:
            continue
        center = np.median(z[core])
        if b['label']=='pedestrian' and foreground:
            ordered = np.flatnonzero(inside)
            ordered = ordered[np.argsort(z[ordered])]
            groups = np.split(ordered,np.flatnonzero(np.diff(z[ordered])>.75)+1)
            candidates = [g for g in groups if len(g)>=3 and core[g].any()
                          and np.ptp(uv[g,1])>=.25*(hi[1]-lo[1])]
            if not candidates:
                continue
            center = np.median(z[candidates[0]])
        width = 1.6 if b['label']=='vehicle' else .6
        flags[inside & (abs(z-center)<=width)] |= 1 if b['label']=='vehicle' else 2
    return flags


def reference(points,T,annotations):
    flags = np.zeros(len(points),np.uint8)
    for r in annotations:
        c = r['category']
        if c in ('vehicle.bicycle','vehicle.trailer'):
            continue
        xyz = apply(np.linalg.solve(transform(r),T),points)
        whl = np.array(r['size'])
        inside = (np.abs(xyz)<=whl[[1,0,2]]/2).all(axis=1)
        flags[inside] |= 1 if c.startswith('vehicle.') else 2
    return flags


def read_predictions(path,tasks):
    results = {}
    settings = None
    with zipfile.ZipFile(path) as f:
        if sorted(f.namelist())!=[f'{i:03d}.json' for i in range(len(tasks))]:
            raise ValueError('Incomplete or duplicate records')
        for i,t in enumerate(tasks):
            r = json.loads(f.read(f'{i:03d}.json'))
            settings = settings or r['settings']
            if (settings!=r['settings'] or settings['prompt']!=PROMPT or r['task']!=t
                    or parse(r['raw'])!=r['boxes']):
                raise ValueError(i)
            results[i] = r['boxes']
    return results


def demo():
    # Visual inspection of 800 x 450 images, before loading 3D annotations.
    boxes = {36:[(2,70,227,117,302),(1,595,246,709,294),(1,702,238,781,283),(1,780,244,800,278)],
             37:[(1,392,241,416,262),(1,120,249,167,281),(1,0,256,43,301),(1,480,239,510,261)],
             38:[(1,151,211,800,450)]}
    return {i:[dict(label='vehicle' if c==1 else 'pedestrian',
                    bbox_2d=np.rint(np.array(xy)*1000/[800,450,800,450]).astype(int).tolist())
               for c,*xy in group] for i,group in boxes.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results')
    parser.add_argument('--foreground',action='store_true')
    args = parser.parse_args()
    tasks = json.loads((KIT/'tasks.json').read_text())
    predictions = read_predictions(args.results,tasks) if args.results else demo()
    folder = OUT/('vlm' if args.results else 'visual_demo')
    if args.foreground:
        folder = folder.with_name(folder.name+'_near')
    evaluate57(tasks,predictions,folder,args.foreground)


def evaluate57(tasks,predictions,folder,foreground):
    folder.mkdir(exist_ok=True)
    annotations = json.loads((OUT/'reference.json').read_text())
    totals = []
    for token in dict.fromkeys(tasks[i]['token'] for i in predictions):
        with np.load(OUT/token/'scan.npz') as scan:
            points,T = scan['points'],scan['world']
        seen = np.zeros(len(points),bool)
        flags = np.zeros(len(points),np.uint8)
        for i,boxes in predictions.items():
            task = tasks[i]
            if task['token']!=token:
                continue
            with np.load(OUT/token/(task['camera']+'.npz')) as a:
                ids,uv = a['ids'],a['uv']
                local = masks(uv,a['z'],a['size'],boxes,foreground)
                flags[ids] |= local
                seen[ids] = True
                if i==38:
                    im = Image.open(KIT/task['image']).resize((800,450))
                    draw = ImageDraw.Draw(im)
                    for x,y in uv[local>0]/2:
                        draw.ellipse((x-1,y-1,x+1,y+1),fill='#11f7ce')
                    im.save(folder/'overlay.png')
        np.savez_compressed(folder/(token+'.npz'),flags=flags,seen=seen)
        truth = reference(points,T,annotations[token])
        for c in (1,2):
            pred = flags==c
            gt = seen & ((truth&c)>0)
            totals.append([c,int(pred.sum()),int(gt.sum()),int((pred & gt).sum())])
    summary = dict(views=len(predictions),boxes=sum(map(len,predictions.values())))
    for c,label in [(1,'vehicle'),(2,'pedestrian')]:
        p,g,h = map(int,np.sum([row[1:] for row in totals if row[0]==c],axis=0))
        summary[label] = dict(selected=p,reference=g,matched=h,precision=h/p if p else None,
                              recall=h/g if g else None)
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    main()


