"""Select by Pittsburgh dev ADE, never by held-out test error."""
import csv
import json
import numpy as np
import torch
from experiments.train_joint import ROOT, OUT, METHODS, SEEDS, verified, checkpoint, make_model
from experiments.evaluate_temporal import paired


def load(part):
    source = part == "nuScenes"
    path = ROOT / "topk.npz" if source else OUT / f"{part}.npz"
    with np.load(path) as z:
        keep = z["val"] if source else slice(None)
        x,a,y,b,dec = [z[k][keep] for k in ("X","A","Y","B","dec")]
        cluster = z["scene"][keep] if source else z["parent"]
    if not source:
        plan = json.loads((OUT / "split.json").read_text())
        assert set(cluster)=={k for k,v in plan.items() if v==part}
    low = np.linalg.norm(x[:,6:8],axis=1) / x[:,11] < .5
    peak = np.linalg.norm(y,axis=2).max(1)
    groups = dict(all=peak>=0, decel=dec, start=low & (peak>=2), hold=low & (peak<=.5))
    return torch.tensor(x,dtype=torch.float32),torch.tensor(a,dtype=torch.float32),y,b,groups,cluster


@torch.inference_mode()
def errors(method,seed,x,a,y,b):
    p = checkpoint(method,seed)
    model = make_model("time_full")
    model.load_state_dict(p["state"])
    model.eval()
    u = (x-p["mu"])/p["sd"]
    r = torch.cat([model(u[i:i+1024],a[i:i+1024]) for i in range(0,len(x),1024)])
    pred = b + (r.reshape(-1,6,2)*p["scale"]).numpy()
    e = np.linalg.norm(pred-y,axis=2)
    assert np.isfinite(e).all()
    return np.stack([e.mean(1),e[:,-1],pred[:,-1,0]-y[:,-1,0]],1).astype(float)


def save(name, header, rows):
    with (OUT / name).open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def evaluate():
    torch.set_num_threads(3)
    digest = verified()
    rows, contrasts = [], []
    for part in ("dev","nuScenes","test"):
        x,a,y,b,groups,cluster = load(part)
        means = {}
        for method in METHODS:
            runs = {s:errors(method,s,x,a,y,b) for s in SEEDS}
            means[method] = np.mean(list(runs.values()),0)
            for seed,e in [*runs.items(),("mean",means[method])]:
                for label,mask in groups.items():
                    rows.append([part,method,seed,label,int(mask.sum()),len(set(cluster[mask])),
                                 *e[mask].mean(0)])
            print(part,method,len(x),means[method].mean(0),flush=True)
        if part == "dev":
            choice = min(METHODS,key=lambda k:means[k][:,0].mean())
            lock = OUT / "choice.json"
            content = json.dumps(dict(split=digest,criterion="minimum dev ADE",method=choice))
            if lock.exists() and lock.read_text()!=content:
                raise ValueError("Development selection changed")
            lock.write_text(content)
            print("selected",choice,flush=True)
        for left,right in [("mixed","source"),("sequential","source"),("mixed","sequential")]:
            for label,mask in groups.items():
                diff = (means[left]-means[right])[mask,0]
                contrasts.append([part,left,right,label,len(diff),len(set(cluster[mask])),
                                  *paired(diff,cluster[mask])])
    save("joint_scores.csv","domain method seed subset windows clusters ADE FDE signed_final_x",rows)
    save("joint_paired.csv","domain method reference subset windows clusters delta_ADE low high improved",contrasts)


if __name__ == "__main__":
    evaluate()
