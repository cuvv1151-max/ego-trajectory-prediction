"""Development evaluation for a fixed PPO pilot."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root/"results/ppo_scores.csv").open() as f:
    scores = {(r["model"],r["metric"]):float(r["value"]) for r in csv.DictReader(f)
              if r["seed"]=="mean"}

fig,axes = plt.subplots(1,4,figsize=(11,4))
fig.subplots_adjust(left=.13,right=.98,bottom=.22,top=.65,wspace=.30)
fig.text(.04,.88,"PPO and three trajectory selectors",fontsize=17,weight="bold",color="#16354d")
fig.text(.04,.77,"1,652 six-second replays   /   17 Pittsburgh development drives   /   Three seeds",fontsize=10.5)
models = ["original","one","ranked","ppo"]
for i,(key,title) in enumerate([("overlap","Box overlap (%)"),("off_map","Outside map (%)"),
                                ("mean_error","Mean error (m)"),("progress","Progress (m)")]):
    ax = axes[i]
    v = [scores[k,key]*(100 if i<2 else 1) for k in models]
    ax.barh(range(4),v,height=.57,color=["#93a3b7","#6780ad","#475071","#00766c"])
    for j,n in enumerate(v):
        ax.text(n+.035*max(v),j,f"{n:.2f}",va="center",fontsize=9)
    ax.set_xlim(0,max(v)*1.55)
    ax.set_xticks([])
    ax.set_yticks(range(4),["Top score","One query","Reranked","PPO"] if i==0 else [""]*4)
    ax.invert_yaxis()
    ax.tick_params(length=0,pad=7)
    ax.set_title(title,fontsize=10.5,loc="left")
    for edge in ax.spines.values():
        edge.set_visible(False)
fig.text(.04,.08,"Box overlap uses nonreactive vehicle replay. Progress is measured along the recorded path.",color="#43576c",fontsize=9)
fig.savefig(root/"figures/ppo.png",dpi=160)
