"""Plot paired replay effects and the initial input shift."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/corridor_offsets.csv") as f:
        offset = {(r["city"],r["source"]):float(r["median_m"]) for r in csv.DictReader(f)}
    with open("results/corridor_paired.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["reference"]=="student"
                and r["subset"]=="all" and r["metric"]=="mean_error"]
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.7))
    for y,city in enumerate(["train","dev","boston"]):
        for key,dy,c in [("original",-.15,"#287c79"),("filled",.15,"#cf7432")]:
            val = offset[city,key]
            a.barh(y+dy,val,.26,color=c,label=key.capitalize() if y==0 else None)
            a.text(val+.05,y+dy,f"{val:.2f}",va="center",fontsize=9)
    a.axvline(2,ls="--",color="#455b73",lw=1)
    a.set(yticks=[0,1,2],yticklabels=["PIT train","PIT dev","Boston"],ylim=(2.5,-.5),
          xlim=(0,4.5),xlabel="Median absolute lateral offset (m)",title="Initial candidate position")
    for r in rows:
        y = int(r["city"]=="boston")
        moving = r["model"]=="moving"
        p = y + (.13 if moving else -.13)
        c = "#5b699b" if moving else "#cf7432"
        lo,hi,v = [float(r[k]) for k in ("low","high","delta")]
        b.plot([lo,hi],[p,p],lw=2,color=c)
        b.scatter(v,p,c=c,label=("Moving only" if moving else "All fills") if not y else None)
    b.axvline(0,color="#455b73",ls="--",lw=1)
    b.set(yticks=[0,1],yticklabels=["PIT dev","Boston"],ylim=(1.5,-.5),xlim=(-.01,.28),
          title="Change in mean error vs. student",xlabel="Metres with 95% drive intervals")
    for ax in (a,b):
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=2,frameon=False)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig("figures/corridor.png",dpi=175,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
