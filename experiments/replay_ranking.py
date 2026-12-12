"""Replay saved rankings and evaluate a post-hoc low-speed hold safeguard."""
import numpy as np
import torch
from experiments.train_joint import OUT, SEEDS
from experiments.train_hdmap import inputs, clear_lead
from experiments.evaluate_multimodal import save
from experiments.evaluate_temporal import paired
from experiments.rank_candidates import folds
from src.models.ranking import features, Ranker


def guard(x, p, original, full):
    low = x[:,6:8].norm(dim=1)/x[:,11] < .5
    hold = p[torch.arange(len(x)),original].norm(dim=2).amax(1)<=.5
    lead_moves = (x[:,19]>0)&(x[:,20]>.5)
    return torch.where(low & hold & ~lead_moves,original,full)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    x,a,y,_,groups,drives,road = inputs("dev")
    x = clear_lead(x,groups["removed"])
    y = torch.as_tensor(y,dtype=torch.float32)
    with np.load(OUT/"dev.npz") as d:
        ids = d["T"]
    rows = torch.arange(len(x))
    runs = {}
    for seed in SEEDS:
        files = {}
        for key in ("multi_dev","rank_map","rank_dev","one_dev"):
            with np.load(OUT/f"{key}_{seed}.npz") as z:
                np.testing.assert_array_equal(ids,z["T"])
                files[key] = dict(z)
        p = torch.tensor(files["multi_dev"]["pred"])
        logits = torch.tensor(files["multi_dev"]["logits"])
        maps = torch.tensor(files["rank_map"]["features"])
        fold = folds(drives)
        np.testing.assert_array_equal(fold,files["rank_dev"]["fold"])
        feat = torch.cat(features(x,a,p,logits,road,maps),2)
        full = torch.zeros(len(x),dtype=torch.long)
        for j in range(5):
            pack = torch.load(OUT/f"rank_full_{seed}_{j}.pt",map_location="cpu",weights_only=True)
            assert pack["fold"]==j and pack["seed"]==seed
            net = Ranker(feat.size(2))
            net.load_state_dict(pack["state"])
            z = ((feat[fold==j]-pack["mean"])/pack["sd"]).clamp(-6,6)
            full[fold==j] = net(z).argmin(1)
        np.testing.assert_array_equal(full.numpy(),files["rank_dev"]["full"])
        original = logits.argmax(1)
        protected = guard(x,p,original,full)
        for name,t in [("original",p[rows,original]),("full",p[rows,full]),
                       ("guard",p[rows,protected]),("single",torch.tensor(files["one_dev"]["pred"][:,0]))]:
            err = (t-y).norm(dim=2)
            peak = t.norm(dim=2).amax(1)
            runs.setdefault(name,{})[seed] = torch.stack([
                err.mean(1),err[:,-1],err[:,-1]>2,peak<=.5,peak>=2],1).numpy().astype(float)
        i = 24783
        print(seed, "example",original[i].item(),full[i].item(),protected[i].item(),
              p[i,full[i],-1,0].item(), flush=True)
    scores,intervals = [], []
    cols = "ADE FDE miss predicted_hold predicted_start".split()
    for name,r in runs.items():
        r["mean"] = np.mean(list(r.values()),0)
        for seed,data in r.items():
            for label,g in groups.items():
                scores.append([name,seed,label,g.sum(),*data[g].mean(0)])
    for name,reference in [("guard","full"),("guard","original"),("full","single"),("guard","single")]:
        diff = runs[name]["mean"]-runs[reference]["mean"]
        for label,g in groups.items():
            for j,k in enumerate(cols):
                intervals.append([name,reference,label,k,*paired(diff[g,j],drives[g])])
    save("rank_replay","model seed subset windows "+" ".join(cols),scores)
    save("rank_replay_paired","model reference subset metric delta low high drives_lower",intervals)


if __name__=="__main__":
    main()
