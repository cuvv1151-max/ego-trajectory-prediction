"""Compare single plans and closed-loop decisions on matched slowing cases."""
import csv
import matplotlib.pyplot as plt


def main():
    fig,axes = plt.subplots(1,2,figsize=(10.5,3.6),sharey=True)
    for ax,source,metric,title in zip(axes,("open","loop"),("ade","mean_error"),
                                     ("3 s single-plan ADE","6 s replay mean error")):
        with open("results/frenet_"+source+"_pairs.csv") as f:
            stats = {(r["city"],r["model"]):r for r in csv.DictReader(f)
                     if r["reference"]=="student" and r["metric"]==metric and r["subset"]=="slowing_filled"}
        for y,city in enumerate(("dev","boston")):
            for name,offset,color in [("cartesian",-.18,"#506495"),("frenet",.18,"#007764")]:
                r = stats[city,name]
                v,lo,hi = [100*float(r[k]) for k in ("delta","low","high")]
                ax.plot([lo,hi],[y+offset]*2,color=color,lw=2)
                ax.scatter(v,y+offset,s=46,color=color,label=name.capitalize() if y==0 else None)
                ax.annotate(f"{v:+.2f}", (v,y+offset),xytext=(0,7),textcoords="offset points",
                            color=color,ha="center",fontsize=9)
        ax.axvline(0,color="#a1abb7",ls="--",zorder=0)
        ax.set(yticks=[0,1],yticklabels=["Pittsburgh dev (56)","Boston (16)"],ylim=(1.48,-.58),
               xlabel="Change vs. student (cm)",title=title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=.12)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc="lower center")
    fig.suptitle("Slowing episodes with a lead proposal   /   95% drive bootstrap intervals",weight="bold")
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig("figures/frenet.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
