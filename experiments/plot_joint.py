"""Plot paired ADE changes, in centimetres, from the saved summary."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "results/joint_paired.csv").open() as f:
    data = {(r["domain"], r["method"]): r for r in csv.DictReader(f)
            if r["subset"] == "all" and r["reference"] == "source"}

fig, ax = plt.subplots(figsize=(9, 4.1))
fig.subplots_adjust(left=.21, right=.96, top=.70, bottom=.23)
fig.text(.045,.89,"How much does adaptation change trajectory error?",
         fontsize=16, weight="bold",color="#162A42")
fig.text(.045,.8,"ADE change from nuScenes-only training (cm)     /     Lower is better",
         fontsize=11,color="#43576C")
ax.axvline(0,color="#778492",lw=1.2)
for i, domain in enumerate(("test","nuScenes")):
    for j, (method,color) in enumerate((("mixed","#007D76"),("sequential","#AC4E16"))):
        r = data[domain,method]
        x,lo,hi = [100*float(r[k]) for k in ("delta_ADE","low","high")]
        y = 1-i+.15-j*.3
        ax.plot([lo,hi],[y,y],color=color,lw=2.3)
        ax.scatter(x,y,s=57,color=color,label=("Mixed","Sequential")[j] if i==0 else None)
        ax.text(hi+1,y,f"{x:+.1f}",color=color,va="center",fontsize=10,weight="bold")
ax.set_yticks([1,0],["Pittsburgh test","nuScenes val"])
ax.set_xlim(-20,33)
ax.set_ylim(-.45,1.5)
ax.set_xticks([-20,-10,0,10,20,30])
ax.tick_params(length=0,pad=8,labelcolor="#233E56")
ax.grid(axis="x",alpha=.22)
ax.set_axisbelow(True)
for edge in ax.spines.values():
    edge.set_visible(False)
ax.legend(loc="upper right",frameon=False,ncol=2)
fig.text(.045,.055,"Intervals show 95% paired bootstrap estimates across 32 drives or 170 scenes, averaged over three seeds.",
         fontsize=9,color="#43576C")
fig.savefig(root/"figures/joint_transfer.png",dpi=160)
