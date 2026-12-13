"""Two diagnostic turn windows chosen by the signed endpoint gain at seed 17."""
import matplotlib.pyplot as plt
import numpy as np
from experiments.route_bank import DIR,read,load,labels,batch,score,blend


def main():
    c,d = read(["dev"]),load("dev")
    p,z,_,truth = batch(c,17)
    ids = np.flatnonzero(labels(d,c)["turn"])
    with np.load(DIR/"routes_17.npz") as a:
        import torch
        arc = torch.from_numpy(a["arc"])
        mapped = torch.from_numpy(a["mapped"])
        diff = a["arc8/minfde"]-a["map8/minfde"]
        chosen = [ids[diff[ids].argmax()],ids[diff[ids].argmin()]]
    q,w = score(p,z,mapped,4)
    pred = blend(q,w.softmax(1))
    fig,axes = plt.subplots(1,2,figsize=(10,5))
    for j,(ax,i) in enumerate(zip(axes,chosen)):
        for tracks,color,width,label,style in [
                (arc[i],"#9572ba",1.1,"Arc proposals","-."),(p[i],"#8493a6",1.3,"Original","--"),(mapped[i],"#108e87",1.6,"Map proposals","-"),
                (pred[i:i+1],"#ce5b2b",2.2,"Map-8 blend",":"),(truth[i:i+1],"#142744",2.3,"Recorded","-")]:
            for k,tr in enumerate(tracks):
                x,y = np.vstack([[0,0],tr.numpy()]).T
                ax.plot(x,y,style,color=color,lw=width,label=label if not k else None)
                ax.scatter(x[-1],y[-1],s=14,c=color)
        ax.set_aspect("equal",adjustable="datalim")
        ax.autoscale()
        ax.set_title(str(d["T"][i])[:12]+f"   /   endpoint gain {diff[i]:+.2f} m")
        ax.set_xlabel("Forward (m)")
        ax.set_ylabel("Left (m)")
        ax.grid(alpha=.2)
    fig.suptitle("Boston turns   /   largest gain and loss vs. eight arc-control candidates",weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.07,1,.98))
    fig.savefig("figures/route_bank.png",dpi=160)


if __name__=="__main__":
    main()
