"""Drive-level replay comparisons against the same nonlinear value encoder."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/cross_pairs.csv") as f:
        rows = {(r["subset"],r["ref"]):r for r in csv.DictReader(f)
                if r["metric"]=="mean_error"}
    fig,axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,ref,title in zip(axes,("student","uniform_mlp"),("vs. frozen student","vs. matched uniform pooling")):
        ax.axvline(0,color="#8290a5",ls="--",lw=1)
        for i,name in enumerate(("slow_multi","multi","hold","start","slowing","all")):
            r = rows[name,ref]
            v,l,h = [float(r[j])*100 for j in ("delta","lo","hi")]
            ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt="o",capsize=4,lw=2,
                        color="#087e71" if v<0 else "#be512e")
        ax.set_yticks(range(6),["Multi + slowing","Multi","Hold","Start","Slowing","All"])
        ax.set_ylim(-.5,5.5)
        ax.set_title(title)
        ax.set_xlabel("Change in 6 s mean error (cm)")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("Cross-attention   /   Boston development   /   95% drive intervals",weight="bold")
    fig.tight_layout()
    fig.savefig("figures/cross.png",dpi=160)


if __name__=="__main__":
    main()
