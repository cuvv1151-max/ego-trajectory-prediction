"""Show changes against the frozen student in both evaluation modes."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/score_calibration_pairs.csv") as f:
        rows = {(r["mode"],r["metric"]):r for r in csv.DictReader(f)
                if r["ref"]=="student" and r["subset"]=="all"}
    fig,axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,k,title in zip(axes,("ade","mean_error"),("3 s open-loop ADE","6 s replay mean error")):
        ax.axvline(0,color="#8290a5",ls="--",lw=1)
        for i,m in enumerate(("joint","rank","ade_head","adaptive","fixed")):
            r = rows[m,k]
            v,l,h = [float(r[j])*100 for j in ("delta","lo","hi")]
            ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt="o",capsize=4,lw=2,
                        color="#087e71" if v<0 else "#be512e")
        ax.set_yticks(range(5),["Joint","ADE + ranking","ADE head","Adaptive T","Fixed T = 2"])
        ax.set_ylim(-.5,4.5)
        ax.set_title(title)
        ax.set_xlabel("Change vs. student (cm)")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("Boston development   /   1,683 scenes   /   95% drive intervals",weight="bold")
    fig.tight_layout()
    fig.savefig("figures/score_calibration.png",dpi=160)


if __name__=="__main__":
    main()
