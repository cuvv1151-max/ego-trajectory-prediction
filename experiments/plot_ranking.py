"""Plot development tradeoffs for the frozen four-candidate set."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root/"results/rank_replay.csv").open() as f:
    r = {(v["model"],v["subset"]):v for v in csv.DictReader(f) if v["seed"]=="mean"}
fig,axes = plt.subplots(1,3,figsize=(10,4))
fig.subplots_adjust(left=.14,right=.97,bottom=.21,top=.65,wspace=.34)
fig.text(.035,.89,"Choosing among four fixed trajectories",fontsize=17,weight="bold",color="#15304a")
fig.text(.035,.78,"Pittsburgh development   /   17 drives   /   Lower is better in all three panels",color="#465868")
for i,(label,key,title,limit) in enumerate([
        ("all","ADE","Overall ADE (m)",.76),("start","ADE","Start ADE (m)",1.95),
        ("hold","predicted_start","False starts (%)",1.72)]):
    ax = axes[i]
    values = [float(r[k,label][key])*(100 if i==2 else 1) for k in ("original","full","guard")]
    ax.barh([2,1,0],values,color=["#8496aa","#007c73","#d58934"],height=.55)
    for j,v in enumerate(values):
        ax.text(v+limit*.025,2-j,format(v,".2f" if i==2 else ".3f"),va="center",fontsize=10)
    ax.set_title(title,fontsize=11,color="#15304a")
    ax.set_xlim(0,limit)
    ax.set_xticks([])
    ax.set_yticks([2,1,0],["Original","Reranked","Hold guard"] if i==0 else [""]*3)
    ax.tick_params(length=0,pad=7)
    for edge in ax.spines.values():
        edge.set_visible(False)
fig.text(.035,.08,"False start = predicted displacement reaches 2 m during a recorded hold. The hold guard is exploratory.",fontsize=9,color="#465868")
fig.savefig(root/"figures/ranking.png",dpi=160)
