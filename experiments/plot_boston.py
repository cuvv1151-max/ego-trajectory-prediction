"""Compare fixed policies across development, historical holdout and Boston."""
import csv
import matplotlib.pyplot as plt


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, group, title in zip(axes, ("start", "hold"), ("Start crossing", "False departure")):
        for y, file in enumerate(("calibration", "holdout", "boston")):
            with open("results/"+file+"_paired.csv") as f:
                row, = [r for r in csv.DictReader(f) if r["model"] == "penalty_075" and
                        r["reference"] == "student" and r["subset"] == group and r["metric"] == "reaches_2m"]
            v, lo, hi = [100*float(row[k]) for k in ("delta","low","high")]
            color = ["#8794a7","#497a9e","#007569"][y]
            ax.plot([lo,hi],[y,y],color=color,lw=3,solid_capstyle="round")
            ax.scatter(v,y,color=color,s=56,zorder=4)
            ax.annotate(f"{v:+.2f}", (v,y), xytext=(0,10), textcoords="offset points", ha="center")
        ax.axvline(0, color="#a8b1bc", linestyle="--", zorder=0)
        ax.set(yticks=[0,1,2],yticklabels=["Pittsburgh dev","Pittsburgh holdout","Boston"],
               ylim=(2.4,-.55),title=title,xlabel="Change in percentage points")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Calibrated model minus student   /   95% drive bootstrap intervals",weight="bold")
    fig.tight_layout(pad=1.4)
    fig.savefig("figures/boston.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
