"""A reproducible start example with a missed top choice and a successful alternative."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
folder = root / "artifacts/joint"
with np.load(folder/"dev.npz") as d, np.load(folder/"multi_dev_17.npz") as m:
    np.testing.assert_array_equal(m["T"],d["T"])
    x,y,p,l = d["X"],d["Y"],m["pred"],m["logits"]
    start = (np.linalg.norm(x[:,6:8],axis=1)/x[:,11]<.5)&(np.linalg.norm(y,axis=2).max(1)>=2)
    error = np.linalg.norm(p-y[:,None],axis=-1)
    top = l.argmax(1)
    stop = np.linalg.norm(p[np.arange(len(p)),top],axis=2).max(1)<=.5
    ids = np.where(start & stop & (error[:,:,-1].min(1)<=1) & (y[:,-1,0]>2))[0]
    order = np.argsort(y[ids,-1,0])
    i = ids[order[len(ids)//2]]
    print("start",start.sum(),"top hold",(start&stop).sum(),"example pool",len(ids),"index",i)
    print("median case",d["T"][i][:8],y[i,-1],p[i,:,-1])
pr = np.exp(l[i]-l[i].max())
pr /= pr.sum()
fig,ax = plt.subplots(figsize=(8.6,4.6))
fig.subplots_adjust(left=.115,right=.705,top=.75,bottom=.19)
fig.text(.055,.90,"A start the highest-scored trajectory missed",fontsize=16,weight="bold",color="#18314a")
fig.text(.055,.815,"Pittsburgh development   /   Seed 17   /   Forward displacement in metres",fontsize=10.5,color="#43576c")
t = np.arange(7)*.5
for j,k in enumerate(np.argsort(-pr)):
    ax.plot(t,np.r_[0,p[i,k,:,0]],"o-",color=["#c04417","#2563b3","#8972b1","#90a9c0"][j],
            lw=2.5 if not j else 1.6,ms=4,label=f"Rank {j+1}    {pr[k]:.1%}")
ax.plot(t,np.r_[0,y[i,:,0]],"o--",color="#007455",lw=2.5,ms=4,label="Recorded motion")
ax.set_xticks(t)
ax.set_xlabel("Forecast horizon (s)")
ax.legend(loc="center left",bbox_to_anchor=(1.02,.5),frameon=False,labelspacing=1.1)
ax.grid(axis="y",alpha=.2)
for edge in ax.spines.values():
    edge.set_visible(False)
ax.tick_params(length=0,pad=6)
fig.savefig(root/"figures/multimodal.png",dpi=160)
