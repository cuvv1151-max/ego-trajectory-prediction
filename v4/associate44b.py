"""V4.4b. Run from the Windows repo root, or use --self-test anywhere."""
import argparse, csv, hashlib, json, os, sys, tempfile, unittest
from collections import defaultdict
from pathlib import Path
import numpy as np

ARMS = ('A_box','B_mask','C_mask_depth','D_box_depth')
LABELS = {1:'vehicle',2:'person'}
CAMS = {'CAM_'+s for s in ('FRONT','BACK','FRONT_LEFT','FRONT_RIGHT','BACK_LEFT','BACK_RIGHT')}
WIDTH = {1:1.6,2:0.6}
WEIGHT = '361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f'
def check(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p,value):
    p.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')

def table(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def validate(ids,uv,z,w,h,n):
    k=len(ids)
    check(ids.shape==(k,) and ids.dtype.kind in 'iu' and np.all((ids>=0)&(ids<n))
          and len(np.unique(ids))==k,'Invalid or repeated scan IDs within a view')
    check(uv.shape==(k,2) and z.shape==(k,) and np.isfinite(uv).all()
          and np.all((uv>=0)&(uv<[w,h])) and np.isfinite(z).all() and np.all(z>0),
          'Invalid projection coordinates or depth')

def select(uv,z,box,mask,cls):
    x,y,r,b=box
    h,w=mask.shape
    check(0<=x<r<=w and 0<=y<b<=h,'Bad box')
    inside=((uv>=[x,y])&(uv<[r,b])).all(axis=1)
    u,v=np.floor(uv).astype(int).T
    member=mask[v,u]
    core=(np.abs((uv-[x,y])/[r-x,b-y]-.5)<=.3).all(axis=1)
    def gated(region):
        depths=z[region&core]
        if len(depths)<3:
            return np.zeros(len(z),bool)
        return region & (np.abs(z-np.median(depths))<=WIDTH[cls])
    return inside,member,gated(member),gated(inside)

def masks_for(path,k,h,w):
    if k==0: return np.empty((0,h,w),bool)
    with np.load(path,allow_pickle=False) as f: masks=f['masks']
    check(masks.shape==(k,h,w) and masks.dtype==bool and masks.any(axis=(1,2)).all(),
          'Missing or inconsistent masks in '+str(path))
    return masks

def stats(p,g,h):
    return dict(selected=p,reference=g,matched=h,precision=h/p if p else None,
                recall=h/g if g else None,f1=2*h/(p+g) if p+g else None)

def count(flags,truth,seen,cls):
    pred=(flags==cls)&seen
    gt=((truth&cls)!=0)&seen
    return stats(int(pred.sum()),int(gt.sum()),int((pred & gt).sum()))

def associate(root,out,strict=True):
    seg=root/'v44a/segment'
    base=root/'v57'
    kit=base/'pilot'
    pred=seg/'predictions.json'
    data=json.loads(pred.read_bytes())
    tasks=json.loads((kit/'tasks.json').read_bytes())
    rows=data['rows']
    check(data['task']=='segment' and data['sha256']==WEIGHT,'Unexpected segment model')
    check([r['task'] for r in rows]==tasks,'Task order or identity changed')
    groups=defaultdict(list)
    for i,t in enumerate(tasks):
        token=t['token']
        check(len(token)==32 and all(c in '0123456789abcdef' for c in token),'Bad token')
        groups[token].append(i)
    if strict:
        check(len(tasks)==72 and len(groups)==12 and sum(len(r['boxes']) for r in rows)==226,
              'Expected V4.4a 72 views, 12 scans and 226 instances')
    objects=[]; views=[]; files={}; links=[]; offsets=[0]
    for s,(token,indices) in enumerate(groups.items()):
        check(len(indices)==6 and {tasks[i]['camera'] for i in indices}==CAMS,'Camera mismatch')
        scan=base/token/'scan.npz'
        with np.load(scan) as f: n=len(f['points'])
        files[str(scan.relative_to(root))]=sha(scan)
        seen=np.zeros(n,bool)
        flags=np.zeros((4,n),np.uint8)
        for i in indices:
            t=tasks[i]; row=rows[i]; camera=t['camera']
            image=(kit/t['image']).resolve()
            check(image.is_relative_to((kit/'images').resolve()) and sha(image)==t['sha256'],'Bad image '+str(i))
            w,h=row['size']; boxes=row['boxes']
            path=base/token/(camera+'.npz')
            files[str(path.relative_to(root))]=sha(path)
            with np.load(path) as f:
                check(f['size'].tolist()==[w,h],'Image size mismatch')
                ids,uv,z=f['ids'],f['uv'],f['z']
            validate(ids,uv,z,w,h,n)
            seen[ids]=True
            mp=seg/f'{i:03}.npz'
            masks=masks_for(mp,len(boxes),h,w)
            if boxes: files[str(mp.relative_to(root))]=sha(mp)
            local=np.zeros((4,len(ids)),np.uint8)
            for j,(box,mask) in enumerate(zip(boxes,masks)):
                cat=box['category']
                check(cat in ('car','truck','bus','motorcycle','person'),'Unexpected class')
                cls=2 if cat=='person' else 1
                rec=dict(scan=token,view=i,camera=camera,instance=j,category=cat,label=LABELS[cls],score=box['score'])
                for a,subset in enumerate(select(uv,z,box['xyxy'],mask,cls)):
                    local[a,subset]|=cls
                    rec[ARMS[a]]=int(subset.sum())
                    links.append(ids[subset])
                    offsets.append(offsets[-1]+rec[ARMS[a]])
                objects.append(rec)
            flags[:,ids]|=local
            views.append(dict(scan=s,camera=camera,image=os.path.relpath(image,out).replace(chr(92),'/'),
                 size=[w,h],boxes=[b['xyxy'] for b in boxes],uv=uv.round(3).tolist(),codes=local.tolist()))
        np.savez_compressed(out/(token+'.npz'),flags=flags,seen=seen)
        print('Associated',s+1,'/',len(groups),int(seen.sum()),'unique projected points',flush=True)
    check(len(objects)>0,'No instances')
    table(out/'objects.csv',objects)
    np.savez_compressed(out/'links.npz',ids=np.concatenate(links),offsets=offsets)
    dump(out/'inputs.json',dict(predictions=sha(pred),tasks=sha(kit/'tasks.json'),files=files,
        script=sha(Path(__file__)),arms=ARMS,width_m=WIDTH,core_fraction=.6,min_points=3))
    (out/'review.html').write_text(PAGE.replace('/*DATA*/',json.dumps(views).replace('<',r'\u003c')),encoding='utf8')
    return list(groups),objects

def score(root,out,tokens,objects,reference):
    base=root/'v57'
    ann=base/'reference.json'
    annotations=json.loads(ann.read_bytes())
    scans=[]; totals=[]; paired=[]
    for token in tokens:
        with np.load(base/token/'scan.npz') as f:
            truth=reference(f['points'],f['world'],annotations[token])
        with np.load(out/(token+'.npz')) as f: seen,flags=f['seen'],f['flags']
        check(truth.shape==seen.shape,'Reference mismatch')
        for a,arm in enumerate(ARMS):
            for cls,label in LABELS.items():
                instances=[r for r in objects if r['scan']==token and r['label']==label]
                scans.append(dict(scan=token,arm=arm,label=label,visible=int(seen.sum()),
                    conflicts=int((flags[a]==3).sum()),instances=len(instances),
                    empty=sum(r[arm]==0 for r in instances),**count(flags[a],truth,seen,cls)))
    for label in LABELS.values():
        for arm in ARMS:
            sub=[r for r in scans if r['arm']==arm and r['label']==label]
            sums={k:sum(r[k] for r in sub) for k in ('visible','conflicts','instances','empty')}
            totals.append(dict(label=label,arm=arm,**sums,**stats(*(sum(r[k] for r in sub)
                       for k in ('selected','reference','matched')))))
        for token in tokens:
            rs={r['arm']:r for r in scans if r['scan']==token and r['label']==label}
            for a,b in [(1,0),(2,3),(2,1),(3,0)]:
                x,y=rs[ARMS[a]],rs[ARMS[b]]
                paired.append(dict(scan=token,label=label,contrast=ARMS[a]+' minus '+ARMS[b],
                  **{k:x[k]-y[k] if None not in (x[k],y[k]) else None for k in ('precision','recall','f1','empty')}))
    table(out/'scans.csv',scans)
    table(out/'paired.csv',paired)
    table(out/'totals.csv',totals)
    dump(out/'summary.json',dict(scans=len(tokens),reference_sha256=sha(ann),totals=totals))
    for r in totals:
        print(r['label'],r['arm'],'P/R/F1',*[round(r[k],4) if r[k]!=None else '-' for k in ('precision','recall','f1')],
              'empty',r['empty'],'conflicts',r['conflicts'])
    return totals

PAGE="""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>V4.4b · 点云关联</title>
<style>body{background:#101923;color:#eef3f8;font:16px system-ui;margin:3% auto;width:94%;max-width:1400px}
button,select{background:#213244;color:white;padding:9px;border:1px solid #607485;border-radius:6px}
#wrap{position:relative}img,canvas{width:100%;display:block}canvas{position:absolute;inset:0}
b{color:#43e9ba}em{color:#ffc05d}i{color:#ff7799}</style>
<h2>相机与点云关联 · V4.4b</h2>
<button id="prev">←</button> <select id="pick"></select> <button id="next">→</button>
<select id="arm"><option>A 框</option><option>B 掩码</option><option>C 掩码＋深度</option><option>D 框＋深度</option></select>
<label><input id="bg" type="checkbox" checked>背景点</label>
<p id="info"></p><div id="wrap"><img id="photo" alt="相机原图"><canvas id="points"></canvas></div>
<p><b>● 机动车</b>　<em>● 人员</em>　<i>● 类别冲突</i>　灰色为未选中点。这里显示单相机判断，统计表按扫描去重。</p>
<script>
const views=/*DATA*/, el=id=>document.getElementById(id),pick=el('pick')
views.forEach((d,i)=>pick.add(new Option((i+1)+' / '+views.length+' · '+d.camera+' · '+d.boxes.length+' 框',i)))
function render(delta=0){
pick.selectedIndex=(pick.selectedIndex+delta+views.length)%views.length
const v=views[pick.selectedIndex],c=el('points'),ctx=c.getContext('2d'),s=v.codes[el('arm').selectedIndex]
c.width=v.size[0];c.height=v.size[1];el('photo').src=v.image
ctx.strokeStyle='#ffffffe0';ctx.lineWidth=1.5
for(const [x,y,r,b] of v.boxes)ctx.strokeRect(x,y,r-x,b-y)
const counts=[0,0,0,0]
s.forEach((a,k)=>{counts[a]++;if(!a&&!el('bg').checked)return
const [x,y]=v.uv[k];ctx.fillStyle=['#c2d6eb77','#43e9ba','#ffc05d','#ff7799'][a]
ctx.beginPath();ctx.arc(x,y,a?3:1.2,0,2*Math.PI);ctx.fill()})
el('info').textContent='扫描 '+(v.scan+1)+' · 投影点 '+s.length+' · 机动车 '+counts[1]+' · 人员 '+counts[2]+' · 冲突 '+counts[3]
}
el('prev').onclick=()=>render(-1);el('next').onclick=()=>render(1)
for(const k of ['arm','pick','bg'])el(k).onchange=()=>render()
document.onkeydown=e=>{if(e.target.tagName!=='SELECT'&&['ArrowLeft','ArrowRight'].includes(e.key))render(e.key==='ArrowLeft'?-1:1)}
render()</script></html>"""

class Test(unittest.TestCase):
    def test_axes_depth(self):
        mask=np.zeros((6,10),bool);mask[2,3:7]=True
        uv=np.array([[3.9,2.5],[4,2],[5,2],[6,2],[6,3]])
        a,b,c,d=select(uv,np.array([5,5,5,20,5]),[0,0,10,6],mask,1)
        self.assertEqual([x.sum() for x in (a,b,c,d)],[5,4,3,4])
        self.assertFalse(select(uv[:2],np.ones(2),[0,0,10,6],mask,1)[2].any())

    def test_bad_points(self):
        for u in [-1,10,np.nan]:
            with self.assertRaises(ValueError):
                validate(np.array([0]),np.array([[u,2]]),np.ones(1),10,6,1)

    def test_missing(self):
        self.assertEqual(len(masks_for(None,0,6,10)),0)
        with self.assertRaises(FileNotFoundError):masks_for(Path('absent_44b.npz'),1,6,10)

    def test_fusion(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); t='a'*32; seg=root/'v44a/segment';kit=root/'v57/pilot'
            base=root/'v57'/t;out=root/'out'
            for p in [seg,kit/'images',base,out]:p.mkdir(parents=True)
            np.savez(base/'scan.npz',points=np.zeros((5,3)),world=np.eye(4))
            tasks=[];rows=[]
            for i,cam in enumerate(sorted(CAMS)):
                img=kit/'images'/str(i);img.write_bytes(bytes([i]))
                task=dict(token=t,camera=cam,image='images/'+str(i),sha256=sha(img))
                tasks.append(task)
                boxes=[]
                if i<3:
                    boxes=[dict(category='car' if i<2 else 'person',score=.8,xyxy=[0,0,10,6])]
                    np.savez(seg/f'{i:03}.npz',masks=np.ones((1,6,10),bool))
                rows.append(dict(task=task,boxes=boxes,size=[10,6]))
                ids=np.array([0,1,2] if i<2 else [2] if i==2 else [3])
                np.savez(base/(cam+'.npz'),ids=ids,uv=np.ones((len(ids),2))*3,z=np.ones(len(ids)),size=[10,6])
            dump(kit/'tasks.json',tasks)
            dump(seg/'predictions.json',dict(task='segment',sha256=WEIGHT,rows=rows))
            tokens,objs=associate(root,out,False)
            dump(root/'v57/reference.json',{t:[]})
            totals=score(root,out,tokens,objs,lambda *_:np.array([1,1,2,1,1]))
            self.assertEqual([totals[0][k] for k in ('visible','selected','matched','reference','conflicts')],[4,2,2,3,1])
            self.assertEqual(totals[6]['empty'],1)
            with np.load(out/'links.npz') as z:self.assertEqual(z['offsets'][-1],len(z['ids']))
            dump(kit/'tasks.json',tasks[::-1])
            with self.assertRaises(ValueError): associate(root,out,False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--repo',type=Path,default=Path.cwd())
    args=p.parse_args()
    if args.self_test:
        print("Synthetic test data only. No project metrics.",flush=True)
        unittest.main(argv=[sys.argv[0]],verbosity=2)
        return
    repo=args.repo.resolve()
    root=repo/'artifacts'
    check((repo/'v5/fusion57.py').is_file() and (root/'v44a/segment/predictions.json').is_file(),
          'Run from the original project with V4.4a and V5.7 artifacts.')
    sys.path.insert(0,str(repo))
    os.chdir(repo)
    from v5.fusion57 import reference
    folder=root/'v44b'
    folder.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='run_',dir=folder))
    print('Output:',out,flush=True)
    tokens,objects=associate(root,out)
    score(root,out,tokens,objects,reference)
    print('COMPLETE 12 scans / 72 views / 226 instances',out/'review.html')

if __name__=='__main__':
    main()
