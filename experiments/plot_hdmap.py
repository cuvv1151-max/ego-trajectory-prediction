"""Chart paired development deltas from the aggregate results."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root/"results/hdmap_paired.csv").open() as file:
    rows = {r["subset"]:r for r in csv.DictReader(file)
            if r["model"]=="geometry_filter" and r["ref"]=="control"}
fig,ax = plt.subplots(figsize=(9,4.6))
fig.subplots_adjust(left=.24,right=.95,top=.76,bottom=.21)
fig.text(.045,.90,"Where does HD map fusion help?",fontsize=17,weight="bold",color="#18314a")
fig.text(.045,.82,"Pittsburgh development   /   Change in ADE vs matched control (cm)   /   Lower is better",fontsize=11)
ax.axvline(0,color="#7e8995",lw=1)
labels = ["Overall","Intersection","Deceleration","Start","Hold"]
for i,label in enumerate(["all","junction","decel","start","hold"]):
    d,lo,hi = [100*float(rows[label][k]) for k in ("delta_ADE","low","high")]
    color = "#007668" if d<0 else "#b74716"
    ax.plot([lo,hi],[i,i],color=color,lw=2.5)
    ax.scatter(d,i,color=color,s=65,zorder=3)
    ax.text(hi+.18,i,f"{d:+.2f}",va="center",color=color,weight="bold")
ax.set_yticks(range(5),labels)
ax.set_ylim(4.55,-.55)
ax.set_xlim(-5,4)
ax.grid(axis="x",alpha=.16)
ax.set_axisbelow(True)
ax.tick_params(length=0,pad=7)
for edge in ax.spines.values():
    edge.set_visible(False)
fig.text(.045,.045,"48,023 windows   /   Three seeds   /   95% paired bootstrap intervals over 17 drives",fontsize=10,color="#43576c")
fig.savefig(root/"figures/hdmap.png",dpi=160)
