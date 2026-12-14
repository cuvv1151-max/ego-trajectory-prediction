"""Display all seed estimates. Full systems are contextual references."""
import csv
import numpy as np
import matplotlib.pyplot as plt


def main():
    with open("results/history5_scores.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["subset"]=="all"]
    models = list(dict.fromkeys(r["mode"] for r in rows))
    names = ["Student","Map-8 hard gate","Constant velocity","MLP","GRU","Transformer",
             "+ intent loss","+ map","+ nearby vehicles"]
    fig,axes = plt.subplots(1,2,figsize=(10,5.3),sharey=True)
    for ax,k,title in zip(axes,("ade","mean_error"),("3 s open-loop ADE","6 s replay mean error")):
        ax.axhspan(-.5,1.5,color="#edf3fa")
        for i,m in enumerate(models):
            v = {r["seed"]:float(r["value"]) for r in rows if r["mode"]==m and r["metric"]==k}
            seeds = [val for s,val in v.items() if s!="mean"]
            ax.plot([min(seeds),max(seeds)],[i,i],color="#9caabe",lw=2)
            ax.scatter(seeds,[i]*len(seeds),s=26,color="#8395af")
            ax.scatter(v["mean"],i,marker="D",color="#006d62",s=40,zorder=4)
        ax.set_title(title)
        ax.set_yticks(range(len(models)),names[:len(models)])
        ax.spines[["left","top","right"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_xlabel("Metres (lower is better)")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Boston development   /   dots show seeds, diamonds show means",weight="bold")
    fig.tight_layout()
    fig.savefig("figures/history5.png",dpi=160)


if __name__=="__main__":
    main()
