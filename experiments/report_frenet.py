"""Three-second single-plan evaluation at the recorded initial pose."""
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.train_frenet import Head, MODES, OUT, SEEDS, context, load_student, blend, verified
from experiments.evaluate_temporal import paired
from experiments.corridor import masks, episodes, save
from experiments.replay_policy import observations
from experiments.prepare_distill import logged_xy
from src.features.hdmap import read_map


@torch.no_grad()
def score(city,path,rows,pairs):
    d = episodes(city)
    layers = read_map(path)
    args = d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],list(range(5))
    raw,actors = observations(*args)
    original = raw.copy()
    ctx = context(raw,*args,layers)
    np.testing.assert_array_equal(raw,original)
    truth = logged_xy(d["times"],d["poses"],4)
    g = masks(d)
    with np.load(OUT/f"corridor_initial_{city}.npz") as z:
        np.testing.assert_array_equal(z["idx"],d["idx"])
        g["filled"] = z["info"][:,0]>0
        g["slowing_filled"] = g["filled"] & g["slowing"]
        np.testing.assert_array_equal(g["filled"],ctx[:,0,0]>0)
    scores = {}
    for seed in SEEDS:
        student = load_student(layers,d["parent"],seed,"student")
        pred,prior,obs = student.encode_candidates(d["poses"][:,4],raw,actors)
        logits = student.model(obs,prior)[0].logits
        plans = {"student":blend(pred,logits.softmax(1))}
        for j,name in enumerate(MODES):
            p = torch.load(OUT/f"frenet_head_{name}_{seed}.pt",weights_only=True,map_location="cpu")
            assert (p["digest"],p["seed"],p["mode"])==(verified(),seed,name)
            head = Head()
            head.load_state_dict(p["state"])
            prob = head(logits,pred,torch.from_numpy(ctx[:,j])).softmax(1)
            plans[name] = blend(pred,prob)
            np.testing.assert_array_equal(plans[name][~g["filled"]],plans["student"][~g["filled"]])
        for name,plan in plans.items():
            err = np.linalg.norm(plan.numpy()-truth,axis=2)
            assert np.isfinite(err).all()
            scores[name,seed] = dict(ade=err.mean(1),fde=err[:,-1],
                reaches_2m=(plan.norm(dim=2).amax(1).numpy()>=2).astype(float))
    for name in ("student",*MODES):
        scores[name,"mean"] = {k:np.mean([scores[name,s][k] for s in SEEDS],0)
                               for k in scores[name,SEEDS[0]]}
    for subset,mask in g.items():
        parents = d["parent"][mask]
        for (name,seed),metrics in scores.items():
            for k,v in metrics.items():
                rows.append([city,name,seed,subset,k,len(parents),len(set(parents)),v[mask].mean()])
        for name,ref in (("cartesian","student"),("frenet","student"),("frenet","cartesian")):
            for k,v in scores[name,"mean"].items():
                diff = (v-scores[ref,"mean"][k])[mask]
                pairs.append([city,name,ref,subset,k,*paired(diff,parents)])


if __name__=="__main__":
    torch.set_num_threads(2)
    rows,pairs = [],[]
    for city,path in zip(("dev","boston"),sys.argv[1:]):
        score(city,Path(path),rows,pairs)
    assert len(rows)==576 and len(pairs)==144
    save("frenet_open_scores","city model seed subset metric episodes drives value",rows)
    save("frenet_open_pairs","city model reference subset metric delta low high drives_lower",pairs)
