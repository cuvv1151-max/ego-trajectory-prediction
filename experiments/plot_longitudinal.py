"""Row-normalized confusion matrices averaged over seeds."""
import csv
import numpy as np
import matplotlib.pyplot as plt


def main():
    with open("results/longitudinal_confusion.csv") as f:
        table = list(csv.DictReader(f))
    names = ["Hold/creep","Start","Accel","Cruise","Decel","Stop"]
    fig,axes = plt.subplots(2,2,figsize=(10,8))
    for ax,mode,name in zip(axes.flat,("student","ego","lead","multi"),
                            ("Student trajectory","Ego","Ego + lead","Ego + lead + tracks")):
        rows = [list(row.values())[3:] for row in table if row["mode"]==mode and row["seed"]=="mean"]
        cm = np.asarray(rows,dtype=float)
        mat = 100*cm/cm.sum(1,keepdims=True).clip(min=1)
        ax.imshow(mat,cmap="Blues",vmin=0,vmax=100,aspect="auto")
        ax.set_xticks(range(6),names,rotation=20,fontsize=8)
        ax.set_yticks(range(6),names,fontsize=8)
        ax.set_title(name)
        for i,j in np.ndindex(mat.shape):
            ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",fontsize=9,
                    color="white" if mat[i,j]>55 else "#152d47")
    fig.suptitle("Boston development   /   true behavior by row, prediction by column (%)",weight="bold")
    fig.tight_layout()
    fig.savefig("figures/longitudinal.png",dpi=160)


if __name__=="__main__":
    main()
