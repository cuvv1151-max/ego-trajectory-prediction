"""Rebuild the Singapore 60 figure using the exported CSV files."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from v3.status import ROOT


def read(name):
    with (ROOT / f"results/v38c_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    rows = [x for x in read("frames") if x["seed"] == "17"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    fig.suptitle("Singapore 60   /   Seed 17     •     Six-second replay", fontsize=16, weight="bold")
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="y", color="#dae0e7")
        ax.set_axisbelow(True)
        ax.set_xlabel("Time (s)")
    left, right = axes
    for arm, label, color, style in [
        ("D3","D3 = first D3, then M2","#b44427","-"),
        ("first_M2","First M2, then D3","#9e6506","--"),
        ("M2","M2","#006b72","-")]:
        sub = [x for x in rows if x["arm"] == arm]
        left.plot([float(x["seconds"]) for x in sub], [float(x["error"]) for x in sub],
                  style, color=color, lw=2.5, label=label)
    left.set_title("Ego position error (m)",loc="left")
    left.legend(frameon=False,loc="upper left")
    track = read("actor3")
    right.set_title("Actor 3 constant-velocity error (m)",loc="left")
    xs = [float(x["seconds"]) for x in track]
    ys = [float(x["center_error_m"]) for x in track]
    right.plot(xs,ys,"o-",color="#435c9a",lw=2.5)
    right.set_ylim(0,9)
    right.set_xticks(xs)
    for x,y in zip(xs,ys):
        right.annotate(f"{y:.2f}",(x,y),xytext=(0,10),textcoords="offset points",ha="center")
    fig.savefig(ROOT/"figures/v38c_case60.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
