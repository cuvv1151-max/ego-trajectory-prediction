"""Check the original forward strip against map tokens and observed heading."""
import numpy as np
import torch
from experiments.neighbor_attention import read, DIR, Interaction, SEEDS, save, digest
from experiments.multicity_split import load
from experiments.replay_policy import observations


def main():
    dev = read(["dev"])
    d = load("dev")
    raw,_ = observations(d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],range(5))
    rows = []
    for i,(strip,moving,path,same,opp,unknown,count) in enumerate(dev["audit"]):
        if not (opp or (path and not same) or (strip and not path)):
            continue
        j = 65*i+4
        boxes = d["boxes"][d["offsets"][j]:d["offsets"][j+1]]
        px,py,yaw = d["poses"][i,4]
        c,s = np.cos(yaw),np.sin(yaw)
        local = (boxes[:,1:3]-[px,py])@np.array([[c,-s],[s,c]])
        angle = ""
        if strip:
            b = np.linalg.norm(local-raw[i,13:15],axis=1).argmin()
            angle = abs(np.degrees(np.angle(np.exp(1j*(boxes[b,3]-yaw)))))
        tag = "missing" if not strip else ("discordant" if path and not same else
                                          ("same" if same else "strip_only"))
        t = dev["ctx"][i,0]
        rows.append([str(d["T"][i])[:12],tag,int(dev["slowing"][i]),-raw[i,6]/raw[i,11],
                     raw[i,13] if strip else "",raw[i,14] if strip else "",angle,
                     raw[i,16]+(-raw[i,6]/raw[i,11]) if raw[i,15] else "",
                     t[5]*40 if path else "",t[6]*8 if path else "",t[4]*40 if path else ""])
    save("neighbors_cases","token category slowing ego_mps strip_x strip_y heading_deg strip_vx path_x path_y arc_m",rows)
    ctx = torch.from_numpy(dev["ctx"][dev["audit"][:,-1]>=2])
    rows = []
    for s in SEEDS:
        p = torch.load(DIR/f"attention_{s}.pt",weights_only=True,map_location="cpu")
        assert p["seed"]==s and p["split"]==digest()
        net = Interaction("attention")
        net.load_state_dict(p["state"])
        w = net.weights(ctx).detach()
        shift = (w-Interaction("mean").weights(ctx)).abs().sum(1)/2
        rows.append([s,len(w),shift.mean().item(),shift.max().item()])
    save("neighbors_weights","seed multi mean_tv max_tv",rows)


if __name__=="__main__":
    main()
