"""Compare initial lead coverage and paired six-second slowing errors."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/brake_audit.csv") as f:
        n = {(r["city"],r["subset"]):int(r["episodes"]) for r in csv.DictReader(f)}
    with open("results/brake_paired.csv") as f:
        pairs = {(r["city"],r["model"]):r for r in csv.DictReader(f)
                 if r["subset"]=="slowing" and r["reference"]=="student" and r["metric"]=="mean_error"}
    fig,(a,b) = plt.subplots(1,2,figsize=(10.8,3.5),sharey=True)
    for y,city in enumerate(("dev","boston")):
        left = 0
        for s,c,label in [("active","#09766e","Eligible"),("no_candidate","#e8b866","No candidate"),
                          ("filtered","#933f36","Filtered")]:
            count = n[city,"slowing_"+s]
            width = count*100/n[city,"slowing"]
            a.barh(y,width,left=left,height=.42,color=c,label=label if y==0 else None)
            if width>10:
                a.text(left+width/2,y,str(count),ha="center",va="center",
                       color="white" if s=="active" else "#332714",weight="bold")
            left += width
        for offset,model,color,label in [(-.12,"motion","#66779c","Motion"),(.12,"timing","#09766e","Timing")]:
            r = pairs[city,model]
            v,lo,hi = [1000*float(r[k]) for k in ("delta","low","high")]
            b.plot([lo,hi],[y+offset]*2,lw=2,color=color)
            b.scatter(v,y+offset,c=color,label=label if not y else None,zorder=3)
    b.axvline(0,color="#999999",ls="--",lw=1)
    a.set(yticks=[0,1],yticklabels=["Pittsburgh dev","Boston"],ylim=(1.5,-.5),xlim=(0,100),
          title="Lead availability at the first decision",xlabel="Share of slowing episodes (%)")
    b.set(title="Change in mean error vs. student",xlabel="Millimetres with 95% drive intervals")
    for ax in (a,b):
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),frameon=False,ncol=3,fontsize=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig("figures/braking.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
