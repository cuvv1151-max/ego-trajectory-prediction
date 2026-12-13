from pathlib import Path
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/neighbors_loop_pairs.csv") as f:
        data = {(r["subset"],r["mode"]):r for r in csv.DictReader(f)
                if r["metric"]=="mean_error" and r["ref"]=="student"}
    fig,axes = plt.subplots(1,2,figsize=(9,3.3),sharey=True)
    for ax,k,title in zip(axes,("all","slowing"),("All episodes (1,683)","Slowing (324)")):
        ax.axvline(0,color="#8d99a6",ls="--",lw=1)
        for y,m in enumerate(("attention","mean","single")):
            row = data[k,m]
            v,l,h = [100*float(row[a]) for a in ("delta","lo","hi")]
            ax.errorbar(v,y,xerr=[[v-l],[h-v]],fmt="o",capsize=4,lw=2,
                        color="#02796c" if m=="single" else "#46649b")
        ax.set_yticks([0,1,2],["Attention","Uniform mean","Single"])
        ax.set_ylim(-.55,2.55)
        ax.set_title(title)
        ax.set_xlabel("Change vs. student (cm)")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("Boston development   /   6 s replay error and 95% drive intervals",weight="bold")
    fig.tight_layout()
    fig.savefig(Path("figures/neighbors.png"),dpi=160)


if __name__=="__main__":
    main()
