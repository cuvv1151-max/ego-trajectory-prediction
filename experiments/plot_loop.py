"""Aggregate short-horizon replay figure, no private episode IDs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from experiments.evaluate_loop import align
from experiments.train_joint import OUT,SEEDS

root = Path(__file__).resolve().parents[1]
with np.load(OUT/"replay.npz") as d:
    truth,times = d["poses"][:,4:],d["times"][:,4:]
with (OUT/"loop_scores.csv").open() as f:
    metrics = {(r["model"],r["metric"]):float(r["value"]) for r in csv.DictReader(f)
               if r["seed"]=="mean"}
fig,(ax,bar) = plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={"width_ratios":[1.35,1]})
fig.subplots_adjust(left=.08,right=.97,bottom=.22,top=.72,wspace=.35)
fig.text(.034,.89,"Six seconds of feedback on Pittsburgh drives",fontsize=17,weight="bold",color="#16354d")
fig.text(.035,.80,"1,652 episodes   /   17 development drives   /   New plan every 0.5 seconds",color="#485769",fontsize=11)
styles = [("coast","Coast","#8b98a5"),("original","Top score","#c4672b"),
          ("one","One query","#5162a5"),("ranked","Reranked","#007566")]
for j,(name,label,color) in enumerate(styles):
    curves = []
    for seed in SEEDS:
        with np.load(OUT/f"loop_{seed}.npz") as d:
            pose = align(d[name],times)
            curves.append(np.linalg.norm(pose[:,:,:2]-truth[:,:,:2],axis=2).mean(0))
    curve = np.mean(curves,0)
    np.testing.assert_allclose(curve[1:].mean(),metrics[name,"mean_error"])
    ax.plot(times.mean(0),curve,lw=2.2,label=label,color=color)
    for i,key in enumerate(("overlap","off_map")):
        v = metrics[name,key]*100
        h = 1-i+(1.5-j)*.185
        bar.barh(h,v,height=.15,color=color)
        bar.text(v+.23,h,f"{v:.1f}%",va="center",fontsize=9)
ax.legend(frameon=False,fontsize=9,loc="upper left")
ax.set_xlabel("Time (s)")
ax.set_title("Mean distance to recorded ego (m)",loc="left",fontsize=11)
ax.set_xlim(0,6)
ax.set_ylim(0,9)
ax.grid(axis="y",alpha=.2)
bar.set_yticks([1,0],["Box\noverlap","Outside\nmap"])
bar.set_title("Episodes with an event",loc="left",fontsize=11)
bar.set_xticks([])
bar.set_xlim(0,20)
for axis in (ax,bar):
    axis.tick_params(length=0,pad=6)
    for edge in axis.spines.values():
        edge.set_visible(False)
fig.text(.035,.045,"Recorded traffic does not react. Box overlap is a replay diagnostic, not a real-world collision rate.",fontsize=9,color="#465868")
fig.savefig(root/"figures/closed_loop.png",dpi=160)
