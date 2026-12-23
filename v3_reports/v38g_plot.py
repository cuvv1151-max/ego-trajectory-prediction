"""Map views of the five V3.8g Singapore departures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.replay import off_map
from v3_reports.v38_trace60 import CITY, ROOT, r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map", type=Path)
    path = parser.parse_args().map
    r.check_map(path,CITY)
    layers,_ = r.index_for(path,CITY)
    rings = list(layers[1].values())+layers[2]
    d = r.load(CITY)
    bounds = [p[0] if isinstance(p,tuple) else p for p in rings]
    lo,hi = np.array([p.min(0) for p in bounds]),np.array([p.max(0) for p in bounds])
    def read(name):
        return np.genfromtxt(ROOT/f"results/v38g_{name}.csv",delimiter=",",names=True,dtype=None,encoding="utf8")
    frames = read("frames")
    fig,axes = plt.subplots(5,2,figsize=(11,13),gridspec_kw={"width_ratios":[2.2,1]})
    for row,case in enumerate(read("forks")):
        clip = case["clip"]
        origin = d["poses"][clip,4,:2]
        a = frames[(frames["clip"]==clip)&(frames["arm"]=="ca")]
        b = frames[(frames["clip"]==clip)&(frames["arm"]=="cv")]
        theta = np.arctan2(a["y"][-1],a["x"][-1])
        rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        log,cv,ca = [np.column_stack([z[p+"x"],z[p+"y"]])@rot for z,p in ((a,"log_"),(b,""),(a,""))]
        out = a["outside"].astype(bool)
        pts = np.vstack((log,cv,ca))
        for zoom,ax in enumerate(axes[row]):
            center = ca[out].mean(0) if zoom else (pts.min(0)+pts.max(0))/2
            width = max(4,np.ptp(ca[out],axis=0).max()+2) if zoom else max(*(np.ptp(pts,axis=0)*[1,2.2]),8)+3
            height = width if zoom else width/2.2
            x,y = center
            xx,yy = np.meshgrid(np.linspace(x-width/2,x+width/2,320 if zoom else 550),
                                np.linspace(y-height/2,y+height/2,320 if zoom else 250))
            xy = np.stack([xx,yy],-1)@rot.T+origin
            use = (lo<=xy.max((0,1))).all(1)&(hi>=xy.min((0,1))).all(1)
            mask = off_map(xy,[rings[k] for k in np.flatnonzero(use)])
            ax.contourf(xx,yy,mask.astype(int),levels=[-.5,.5,1.5],colors=["#eef4f5","#b6c7cb"])
            if mask.any() and not mask.all():
                ax.contour(xx,yy,mask.astype(int),levels=[.5],colors="#859ca1",linewidths=.7)
            ax.plot(*log.T,"--",color="#36455a",lw=1.5,label="Logged")
            ax.plot(*cv.T,color="#007a83",lw=2.4,label="CV")
            ax.plot(*ca.T,color="#de722e",lw=1.6,label="CA")
            ax.scatter(*ca[out].T,s=33,facecolors="none",edgecolors="#c01944",zorder=6,label="CA outside")
            ax.set(xlim=(xx.min(),xx.max()),ylim=(yy.min(),yy.max()),aspect="equal")
            ax.tick_params(labelsize=8,length=2)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f'First exit   {a["time"][out][0]:.2f} s' if zoom else
                         f'Clip {clip}    /    seed {case["seed"]}    /    first choice split {case["fork_s"]:.1f} s',
                         loc="left",fontsize=10)
    fig.suptitle("Singapore   /   D3 departures after changing the actor forecast",y=.986,fontsize=15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.5,.967))
    fig.subplots_adjust(top=.91,bottom=.055,hspace=.52,wspace=.06)
    fig.text(.5,.012,"Local metres, rotated per clip. Dark shading lies outside the map. Rings mark rear-axle samples. Right panels zoom in.",ha="center",fontsize=9)
    fig.savefig(ROOT/"figures/v38g_cases.png",dpi=150)


if __name__ == "__main__":
    main()
