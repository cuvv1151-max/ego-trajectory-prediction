"""Exploratory full-resolution check on views with person detections."""
from pathlib import Path
import os,json
from v4.detect44 import BASE,KIT,digest
OUT=BASE.parent/'v44_person'
SEG=BASE/'segment'

def iou(a,b):
    x,y,r,s=a
    u,v,w,z=b
    inter=max(0,min(r,w)-max(x,u))*max(0,min(s,z)-max(y,v))
    return inter/((r-x)*(s-y)+(w-u)*(z-v)-inter)

def decide(box,extra):
    matches=[(iou(box,b['xyxy']),b) for b in extra if iou(box,b['xyxy'])>=.50]
    if not matches:
        return 'keep',None
    winner=max(matches,key=lambda x:x[1]['score'])[1]
    if winner['category'] in ('fire hydrant','parking meter') and winner['score']>=.35:
        if not any(b['category']=='person' and b['score']>=.25 for _,b in matches):
            return 'review',winner
    return 'keep',winner

def run():
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_CONFIG_DIR']=str(BASE.resolve()/'config')
    import torch,ultralytics
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data=json.loads((SEG/'predictions.json').read_bytes())
    rows=data['rows']
    weights=BASE/'yolo26n-seg.pt'
    if digest(weights)!=data['sha256'] or [r['task'] for r in rows]!=json.loads((KIT/'tasks.json').read_bytes()):
        raise ValueError('Input mismatch')
    model=ultralytics.YOLO(str(weights))
    results=[]
    for i,r in enumerate(rows):
        if not any(b['category']=='person' for b in r['boxes']):continue
        t=r['task']
        image=KIT/t['image']
        if digest(image)!=t['sha256']:raise ValueError(i)
        y=model.predict(str(image),imgsz=1600,device='cpu',conf=.10,iou=.7,retina_masks=True,verbose=False)[0]
        extra=[dict(category=model.names[int(c)],score=p,xyxy=xy) for xy,p,c in
               zip(y.boxes.xyxy.tolist(),y.boxes.conf.tolist(),y.boxes.cls.tolist())]
        for j,b in enumerate(r['boxes']):
            if b['category']!='person':continue
            action,w=decide(b['xyxy'],extra)
            results.append(dict(view=i,instance=j,original=b,action=action,match=w,extra=extra))
            print(i,j,round(b['score'],3),action,w and w['category'],w and round(w['score'],3),flush=True)
    (OUT/'review.json').write_text(json.dumps(results,indent=2))
    page(results,rows)

def page(results,rows):
    panels=[]
    for i in sorted({r['view'] for r in results}):
        t=rows[i]['task']
        panels.append(dict(view=i,image=os.path.relpath(KIT/t['image'],OUT).replace(chr(92),'/'),
            camera=t['camera'],boxes=[r for r in results if r['view']==i]))
    template="""<!doctype html><meta charset="utf-8"><title>行人误报复查</title>
<style>body{margin:2vw;background:#10202a;color:#f5fafb;font:16px system-ui}section{position:relative}img,svg{width:100%;display:block}svg{position:absolute;inset:0}select,button{font:inherit;padding:7px}p{color:#c7d6e1}</style>
<h2>行人框复查　640 → 1600</h2><select id="pick"></select> <button id="toggle">切换至原始预测</button>
<p>绿色为保留的行人候选，橙色为待复核设施。仅展示原有行人框及匹配结果。</p>
<section><img id="photo"><svg id="layer" viewBox="0 0 1600 900"></svg></section><p id="note"></p>
<script>
const data=/*ROWS*/,get=id=>document.getElementById(id),sel=get('pick')
data.forEach(v=>sel.add(new Option(v.view+' · '+v.camera)))
sel.selectedIndex=Math.max(0,data.findIndex(v=>v.view===36))
let high=true
function draw(){
const v=data[sel.selectedIndex];get('photo').src=v.image
get('layer').innerHTML=v.boxes.map((r,j)=>{
const b=high&&r.match?r.match:r.original,[x,y,q,z]=b.xyxy,c=high&&r.action==='review'?'#ffbd54':'#51ffd1',u=Math.min(x,1380),h=Math.max(25,y-10-28*j)
return '<rect x="'+x+'" y="'+y+'" width="'+(q-x)+'" height="'+(z-y)+'" stroke="'+c+'" stroke-width="3" fill="none"/><text x="'+u+'" y="'+h+'" fill="'+c+'" stroke="#112" stroke-width="4" paint-order="stroke" font-size="21">'+b.category+' '+b.score.toFixed(3)+'</text>'}).join('')
get('note').textContent=v.boxes.map(r=>'#'+r.instance+' person '+r.original.score.toFixed(3)+' → '+(r.match?r.match.category+' '+r.match.score.toFixed(3):'无匹配')).join('　')
get('toggle').textContent=high?'切换至原始预测':'切换至高分辨率复核'
}
sel.onchange=draw;get('toggle').onclick=()=>{high=!high;draw()};draw()</script>"""
    (OUT/'review.html').write_text(template.replace('/*ROWS*/',json.dumps(panels).replace('<',r'\u003c')),encoding='utf8')


if __name__=='__main__':run()
