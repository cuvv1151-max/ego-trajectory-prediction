"""Scan Context style retrieval. No pose or reference input."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from v4.audit import transform
from v5.audit54 import OUT
from v5.odometry import align, apply, rigid, target, voxel

SECTORS=120


def cloud(row):
    p=np.fromfile(OUT/'clouds'/Path(row['name']).name,'<f4').reshape(-1,5)[:,:3]
    r=np.linalg.norm(p,axis=1)
    return apply(transform(row['calibration']),p[(r>2.5)&(r<50)])


def descriptor(p):
    d=np.zeros((20,SECTORS))
    idx=(np.hypot(p[:,0],p[:,1])/2.5).astype(int)
    angle=np.floor(np.arctan2(p[:,1],p[:,0])*SECTORS/(2*np.pi)).astype(int)%SECTORS
    valid=(idx<20)&(p[:,2]>.35)
    np.maximum.at(d,(idx[valid],angle[valid]),np.minimum(p[valid,2],5.))
    return d/max(np.linalg.norm(d),1e-12)


def rank(spectra,q,ids):
    product=(spectra[ids]*spectra[q].conj()).sum(axis=1)
    scores=np.fft.irfft(product,n=SECTORS,axis=1)
    k,j=np.unravel_index(scores.argmax(),scores.shape)
    return int(ids[k]),float(scores[k,j]),float(j*2*np.pi/SECTORS)


def elevated(p):
    return voxel(p[(p[:,2]>.4)&(p[:,2]<5)],.4)


def refine(src,dst,yaw):
    a,b=elevated(src),elevated(dst)
    if min(len(a),len(b))<100:
        raise ValueError('Too few elevated points')
    # Coarse yaw and translation, then full 6-DoF point-to-plane refinement.
    T=rigid([0,0,yaw],[0,0,0])
    tree=cKDTree(b)
    for limit in (3.,2.,1.2):
        for _ in range(6):
            q=apply(T,a)
            d,ids=tree.query(q)
            good=d<limit
            if good.sum()<60:
                raise ValueError('Sparse match')
            x,y=q[good,:2],b[ids[good],:2]
            cx,cy=x.mean(0),y.mean(0)
            u,v=x-cx,y-cy
            theta=np.arctan2((u[:,0]*v[:,1]-u[:,1]*v[:,0]).sum(),(u*v).sum())
            step=rigid([0,0,theta],[0,0,0])
            step[:2,3]=cy-step[:2,:2]@cx
            T=step@T
    T,*_=align(voxel(src,.45),target(voxel(dst,.35)),T,iterations=18)
    fitted=apply(T,a)
    overlap=min(np.mean(tree.query(fitted)[0]<.6),np.mean(cKDTree(fitted).query(b)[0]<.6))
    return T,float(overlap)


def eligible(rows,i):
    q=rows[i]
    return np.array([j for j,r in enumerate(rows[:i]) if r['log']!=q['log']
                     and r['location']==q['location'] and r['time']<q['time']],dtype=int)


def retrieve():
    rows=json.loads((OUT/'queries.json').read_text())
    grids=np.stack([descriptor(cloud(t)) for t in rows])
    spectra=np.fft.rfft(grids,axis=2)
    ring=grids.mean(axis=2)
    matches=[]
    for i,row in enumerate(rows):
        candidates=eligible(rows,i)
        if not len(candidates):
            continue
        shortlist=candidates[np.argsort(np.linalg.norm(ring[candidates]-ring[i],axis=1))[:20]]
        j,score,yaw=rank(spectra,i,shortlist)
        rec=dict(query=i,match=j,score=score,yaw=yaw,accepted=False)
        if score>=.68:
            try:
                T,overlap=refine(cloud(row),cloud(rows[j]),yaw)
                rec.update(matrix=T.tolist(),overlap=overlap,
                           accepted=bool(overlap>=.55 and np.linalg.norm(T[:2,3])<=5))
            except (ValueError,np.linalg.LinAlgError) as e:
                rec['error']=str(e)
        matches.append(rec)
        if len(matches)%100==0:
            print(len(matches),'queries',flush=True)
    (OUT/'matches.json').write_text(json.dumps(matches,allow_nan=False))
    print(len(matches),'retrieved',sum(m['accepted'] for m in matches),'accepted')


if __name__=='__main__':
    retrieve()
