"""Score independent minima, first choice, and lane/connector/intersection coverage."""
import csv
from pathlib import Path
import sys
import torch
import numpy as np
from scipy.spatial import cKDTree
from src.features.hdmap import read_map, inside
from src.models.multimodal import metrics, distances
from experiments.train_joint import OUT, SEEDS
from experiments.evaluate_temporal import paired
from experiments.train_hdmap import inputs


def outside(pred, poses, rings):
    """Per-trajectory indicator of any uncovered sample. No interpolation."""
    c, s = np.cos(poses[:,2]), np.sin(poses[:,2])
    rot = np.stack([c,-s,s,c],1).reshape(-1,2,2)
    world = np.einsum("nij,nktj->nkti",rot,pred)+poses[:,None,None,:2]
    tree = cKDTree(world.reshape(-1,2))
    hit = np.zeros(len(tree.data),bool)
    for ring in rings:
        hit[inside(tree,ring)] = True
    return ~hit.reshape(world.shape[:-1]).all(2)


def save(name, header, rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def main(path):
    torch.set_num_threads(3)
    _,_,y,_,groups,drives,_ = inputs("dev")
    y = torch.tensor(y,dtype=torch.float32)
    with np.load(OUT/"poses_dev.npz") as p, np.load(OUT/"dev.npz") as z:
        poses, keys = p["poses"], z["T"]
        np.testing.assert_array_equal(keys,p["T"])
    with Path("results/hdmap_scores.csv").open() as f:
        ref = {int(r["seed"]):r for r in csv.DictReader(f)
               if r["model"]=="geometry_filter" and r["subset"]=="all" and r["seed"]!="mean"}
    _, areas, junctions, _ = read_map(path)
    rings = list(areas.values())+junctions
    gt_out = outside(y.numpy()[:,None],poses,rings)[:,0]
    runs, bins, usage = {}, [], []
    for seed in SEEDS:
        with np.load(OUT/f"multi_dev_{seed}.npz") as data:
            np.testing.assert_array_equal(keys,data["T"])
            pred, logits, single = [torch.from_numpy(data[k]) for k in ("pred","logits","single")]
        with np.load(OUT/f"one_dev_{seed}.npz") as data:
            np.testing.assert_array_equal(keys,data["T"])
            np.testing.assert_array_equal(single.numpy(),data["single"])
            one = torch.from_numpy(data["pred"][:,0])
        prob = logits.softmax(1)
        torch.testing.assert_close(prob.sum(1),torch.ones(len(y)))
        avg = (pred*prob[:,:,None,None]).sum(1)
        m = {k:v.numpy() for k,v in metrics(pred,logits,y).items()}
        for label,t in [("base",single),("weighted",avg),("one",one)]:
            ade,fde = distances(t[:,None],y)
            m[label+"ADE"],m[label+"FDE"] = ade[:,0].numpy(),fde[:,0].numpy()
            m[label+"Miss"] = (fde[:,0]>2).numpy()
        for metric in ("ADE","FDE"):
            np.testing.assert_allclose(m["base"+metric].mean(),float(ref[seed][metric]),atol=1e-5)
        assert (m["minADE"]<=m["ADE"]+1e-6).all()
        top = logits.argmax(1).numpy()
        winner = distances(pred,y)[0].argmin(1).numpy()
        for j in range(4):
            usage.append([seed,j,int((top==j).sum()),int((winner==j).sum()),prob[:,j].mean().item()])
        ix = np.minimum((m["confidence"]*10).astype(int),9)
        for j in np.unique(ix):
            sel = ix==j
            bins.append([seed,j/10,int(sel.sum()),m["confidence"][sel].mean(),m["correct"][sel].mean()])
        print("Checking map coverage",seed,flush=True)
        out = outside(torch.cat([pred,single[:,None],avg[:,None],one[:,None]],1).numpy(),poses,rings)
        m["truthOutside"] = gt_out
        m["baseOutside"],m["weightedOutside"] = out[:,4],out[:,5]
        m["oneOutside"] = out[:,6]
        m["topOutside"] = out[np.arange(len(top)),top]
        m["fractionOutside"] = out[:,:4].mean(1)
        m["allOutside"] = out[:,:4].all(1)
        runs[seed] = m
    cols = list(m)
    runs["mean"] = {k:np.mean([r[k] for r in runs.values()],0,dtype=float) for k in cols}
    rows, contrasts = [], []
    for seed,run in runs.items():
        for label,g in groups.items():
            rows.append([seed,label,g.sum(),len(set(drives[g])),*[run[k][g].mean() for k in cols]])
    for label,g in groups.items():
        for k,refkey in [("ADE","oneADE"),("weightedADE","oneADE"),("minADE","oneADE"),
                         ("ADE","baseADE"),("minADE","baseADE"),("weightedADE","baseADE"),
                         ("miss","baseMiss"),("minMiss","baseMiss"),("topOutside","baseOutside")]:
            delta = runs["mean"][k][g] - runs["mean"][refkey][g]
            contrasts.append([label,k,refkey,*paired(delta,drives[g])])
    save("multi_scores","seed subset windows drives "+" ".join(cols),rows)
    save("multi_paired","subset metric reference delta low high improved_drives",contrasts)
    save("multi_calibration","seed bin_start windows mean_confidence best_ADE_accuracy",bins)
    save("multi_usage","seed query highest_score least_ADE mean_probability",usage)


if __name__=="__main__":
    main(Path(sys.argv[1]))
