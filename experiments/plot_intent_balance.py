"""Show the three-second classifier and six-second replay separately."""
import csv
import matplotlib.pyplot as plt


def main():
    with open("results/balance_classes.csv") as f:
        data = [r for r in csv.DictReader(f) if r["seed"]=="mean"]
    with open("results/balance_scores.csv") as f:
        replay = {(r["mode"],r["subset"]):100*float(r["value"]) for r in csv.DictReader(f)
                  if r["seed"]=="mean" and r["metric"]=="reaches_2m"}
    fig,axes = plt.subplots(1,3,figsize=(11,4),sharey=True)
    modes = [r["mode"] for r in data]
    labels = ["CE","Weighted CE","Focal","Balanced sampling","Hierarchical","Calibrated"]
    names = ["3 s start recall","3 s false start rate","6 s false departure rate"]
    for ax,title,k in zip(axes,names,("recall","hold_fpr","replay")):
        vals = [100*float(r[k]) for r in data] if k!="replay" else [replay[m,"hold"] for m in modes]
        ax.barh(range(6),vals,height=.56,color="#087e71" if k=="recall" else "#536b98")
        if k=="replay":
            ax.axvline(replay["student","hold"],ls="--",color="#a04422",label="Student")
            ax.set_title("6 s false departure rate\nStudent (dashed) 10.27%",fontsize=10)
        for i,v in enumerate(vals):
            ax.text(v+.35,i,f"{v:.2f}%",va="center",fontsize=9)
        ax.set_xlim(0,max(vals)*1.4+1)
        ax.set_yticks(range(6),labels)
        if k!="replay":
            ax.set_title(title,fontsize=11)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_xlabel("Percent")
    axes[0].invert_yaxis()
    fig.suptitle("Boston development  /  low-speed classification and replay",weight="bold")
    fig.tight_layout()
    fig.savefig("figures/intent_balance.png",dpi=160)


if __name__=="__main__":
    main()
