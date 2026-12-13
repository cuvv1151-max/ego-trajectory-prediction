"""Plot the fixed methods with paired intervals on development and test."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def rows(name):
    with (Path("results")/f"multicity_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), sharey=True)
    methods = ["pittsburgh", "joint", "finetune"]
    for ax, subset, title in zip(axes, ("all","slowing"), ("All episodes", "Slowing episodes")):
        for stage,offset,color,label in (("dev",-.13,"#546794","Boston development"),
                                         ("test",.13,"#007767","Boston test")):
            stats = {r["model"]:r for r in rows(stage+"_pairs") if r["reference"]=="student"
                     and r["subset"]==subset and r["metric"]=="mean_error"}
            for i,method in enumerate(methods):
                delta,lo,hi = [100*float(stats[method][k]) for k in ("delta","low","high")]
                ax.plot([lo,hi],[i+offset]*2,lw=2,color=color)
                ax.scatter(delta,i+offset,s=38,color=color,label=label if i==0 else None,zorder=3)
        ax.axvline(0,ls="--",color="#889496",lw=1,zorder=0)
        ax.set(ylim=(2.5,-.55),yticks=[0,1,2],yticklabels=["Pittsburgh only","Joint","Fine-tuning"],
               xlabel="Change in 6 s mean error (cm)",title=title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=.09)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=2)
    fig.suptitle("Frenet branch vs. frozen student   /   95% drive bootstrap intervals",weight="bold")
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig("figures/multicity.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
