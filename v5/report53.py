"""Report global horizontal errors and descriptive one-second subgroups."""
import csv
import json

import numpy as np
from v4.audit import transform
from v5.deskew53 import ROOT, OUT, SCENES
from v5.evaluate import evaluate, rmse


def local_steps(world,i,j):
    yaw=np.arctan2(world[i,1,0],world[i,0,0])
    x,y=(world[j,:2,3]-world[i,:2,3]).T
    c,s=np.cos(yaw),np.sin(yaw)
    return np.column_stack((c*x+s*y,-s*x+c*y))


def windows(ref,times):
    i,j=np.where(abs(times[None,:]-times[:,None]-1000000)<25000)
    dt=(times[j]-times[i])/1e6
    d=local_steps(ref,i,j)
    yaw=np.unwrap(np.arctan2(ref[:,1,0],ref[:,0,0]))
    turn=np.abs(np.degrees(yaw[j]-yaw[i]))/dt>=10
    fast=np.linalg.norm(d,axis=1)/dt>=10
    return i,j,d,{'all':np.ones(len(i),bool),'turn':turn,'fast':fast}


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    records=[]
    errors={}
    groups={}
    for s in SCENES:
        reference=json.loads((ROOT/s/'reference.json').read_text())
        ref=np.stack([transform(r) for r in reference])
        times=np.array([r['timestamp'] for r in reference])
        i,j,d,masks=windows(ref,times)
        for arm in ('base','extra'):
            with np.load(OUT/f'{s}_{arm}.npz') as f:
                np.testing.assert_array_equal(times,f['times'])
                pose,stats=f['poses'],f['stats']
            m,_,_=evaluate(times,pose,ref)
            world=ref[0]@pose
            error=np.linalg.norm(world[:,:2,3]-ref[:,:2,3],axis=1)
            errors[s,arm]=error
            relative=np.linalg.norm(local_steps(world,i,j)-d,axis=1)
            for k,mask in masks.items():
                groups.setdefault((arm,k),[]).extend(relative[mask])
            records.append(dict(scene=s,arm=arm,xy_rmse=rmse(error),final_xy=float(error[-1]),
                                rpe_xy=rmse(relative),ate_3d=m['ate_rmse_m'],
                                mean_ms=float(np.mean(stats[:,3])),p95_ms=float(np.percentile(stats[:,3],95)),
                                over50=int(sum(stats[:,3]>50)),limit_hits=int(sum(stats[:,0]>=12))))
        np.savetxt(OUT/(s+'_xy.csv'),np.column_stack(((times-times[0])/1e6,errors[s,'base'],errors[s,'extra'])),
                   delimiter=',',header='time_s,base_m,extra_m',comments='')
    write('paired.csv',records)
    write('windows.csv',[dict(arm=a,group=k,count=len(v),rpe_xy=rmse(v) if v else None)
                         for (a,k),v in groups.items()])
    summary={}
    for a in ('base','extra'):
        selection=[r for r in records if r['arm']==a]
        summary[a]={k:float(np.mean([r[k] for r in selection]))
                    for k in ('xy_rmse','final_xy','rpe_xy','ate_3d','mean_ms','p95_ms')}
    (OUT/'means.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    fig.subplots_adjust(left=.085,right=.98,top=.78,bottom=.12,wspace=.18,hspace=.45)
    fig.text(.08,.91,'V5.3    /    Additional LiDAR motion compensation',fontsize=17,weight='bold',color='#142b43')
    fig.text(.08,.85,'Horizontal position error in metres    /    Initial pose alignment only    /    Independent vertical scales',fontsize=11)
    for ax,s in zip(axes.flat,SCENES):
        arr=np.loadtxt(OUT/(s+'_xy.csv'),delimiter=',',skiprows=1)
        for col,label,color,style in [(1,'Base','#0a6781','-'),(2,'Extra','#c45320','--')]:
            ax.plot(arr[:,0],arr[:,col],color=color,ls=style,lw=1.8,label=f'{label}  {rmse(arr[:,col]):.3f} m')
        ax.set_title(s,loc='left',weight='bold')
        ax.set(xlim=(0,20),ylim=(0,None))
        ax.legend(title='XY RMSE',loc='upper left',fontsize=8,title_fontsize=8,framealpha=.8)
        ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    fig.supxlabel('Time (s)',fontsize=11)
    fig.supylabel('Horizontal error (m)',fontsize=11,y=.45)
    fig.savefig(OUT/'horizontal.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    main()
