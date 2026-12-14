"""Show matched replay differences in their natural units."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/gate_pairs.csv") as f:
        table = {(r["subset"],r["metric"],r["mode"]):r for r in csv.DictReader(f)
                 if r["ref"]=="student"}
    fig,axs = plt.subplots(1,3,figsize=(11,4.1),sharey=True)
    for ax,(g,k,title,unit) in zip(axs,[
            ("all","mean_error","All scenes","cm"),
            ("turn","mean_error","Turns","cm"),
            ("hold","reaches_2m","False departures","percentage points")]):
        ax.axvline(0,color="#8896a8",ls="--",lw=1)
        for i,m in enumerate(("rank_gate","rank","soft","hard","map8")):
            row = table[g,k,m]
            v,l,h = [float(row[key])*100 for key in ("delta","lo","hi")]
            color = "#087e71" if h<0 else ("#b84f29" if l>0 else "#516589")
            ax.errorbar(v,i,xerr=[[max(0,v-l)],[max(0,h-v)]],fmt="o",color=color,lw=2,capsize=3)
        ax.set_title(title)
        ax.set_xlabel("Change ("+unit+")")
        ax.set_yticks(range(5),["Rank + hard gate","Rank","Soft gate","Hard gate","Map-8"])
        ax.set_ylim(-.5,4.5)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("6 s replay vs. student   /   Boston development   /   95% drive intervals",weight="bold")
    fig.tight_layout()
    fig.savefig("figures/route_gate.png",dpi=160)


if __name__=="__main__":
    main()
