"""Fit on Pittsburgh alone and replay fixed motion and timing heads."""
import sys
import json
import hashlib
from pathlib import Path
import torch
import numpy as np
from experiments.holdout import LOCK, manifest
from experiments.train_ppo import OUT, SEEDS, verified, read_replay
from experiments.train_distill import load_student, blend
from experiments.evaluate_loop import measure, align
from experiments.evaluate_multimodal import save
from experiments.closed_loop import run
from src.features.hdmap import read_map
from src.models.braking import MODES, BrakeHead, design, context


def episodes(city):
    if city == "dev":
        return read_replay("dev")
    if city == "boston":
        from experiments.boston import data
        return data()
    raise ValueError(city)


def fit(student, d, seed):
    pack = torch.load(OUT/f"distill_data_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["digest"],pack["seed"]) == (verified(),seed)
    np.testing.assert_array_equal(pack["idx"].numpy(),d["idx"])
    obs, prior, pred, _, truth = pack["data"]
    keep, _ = context(obs)
    obs, prior, pred, truth = [v[keep] for v in (obs, prior, pred, truth)]
    with torch.no_grad():
        logits = student.model(obs,prior)[0].logits
    rows = []
    for mode in MODES:
        head = BrakeHead(mode)
        terms = design(obs,pred,mode)
        opt = torch.optim.Adam(head.parameters(), lr=.03)
        for step in range(101):
            plan = blend(pred,head(logits,terms).softmax(1))
            ade = (plan-truth).norm(dim=2).mean()
            if step in (0,100):
                rows.append([seed, mode, step, len(keep), len(obs), ade.item()])
            if step == 100:
                break
            loss = ade + .001 * head.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.save(dict(mode=mode,seed=seed,digest=verified(),state=head.state_dict()),
                   OUT/f"brake_{mode}_{seed}.pt")
    print(rows,flush=True)
    save(f"brake_train_{seed}","seed model step anchors eligible ade",rows)


class Policy:
    def __init__(self,student,head,mode):
        self.student,self.head,self.mode = student,head,mode
        self.active = []

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        pred,prior,obs = self.student.encode_candidates(pose,raw,actors)
        self.active.append(context(obs)[0].numpy())
        logits = self.student.model(obs,prior)[0].logits
        return blend(pred,self.head(logits,design(obs,pred,self.mode)).softmax(1)).numpy()


def evaluate(layers,seed,city):
    d = episodes(city)
    with np.load(OUT/"train.npz") as train:
        for k in ("T","parent"):
            assert set(train[k]).isdisjoint(d[k])
    student = load_student(layers,d["parent"],seed,"student")
    rings = list(layers[1].values()) + layers[2]
    result = dict(idx=d["idx"],parent=d["parent"])
    ref = "student_dev" if city=="dev" else "boston_student"
    for mode in ("student", *MODES):
        if mode=="student":
            with np.load(OUT/f"{ref}_{seed}.npz") as cache:
                np.testing.assert_array_equal(cache["idx"],d["idx"])
                trace = cache["trace"]
        else:
            file = OUT/f"brake_{mode}_{seed}.pt"
            pack = torch.load(file,weights_only=True,map_location="cpu")
            assert (pack["mode"],pack["seed"],pack["digest"]) == (mode,seed,verified())
            result[mode+"_hash"] = hashlib.sha256(file.read_bytes()).hexdigest()
            head = BrakeHead(mode)
            head.load_state_dict(pack["state"])
            policy = Policy(student,head.eval(),mode)
            trace = run(policy,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
            active = np.stack(policy.active)
            assert len(active)==12
            result[mode+"_active"] = active
            np.savez(OUT/f"brake_{city}_{mode}_{seed}.npz",idx=d["idx"],trace=trace)
        np.testing.assert_allclose(trace[:,0,:3],d["poses"][:,4])
        pose = align(trace,d["times"][:,4:])
        stats = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],rings,trace)
        stats["reaches_2m"] = (np.linalg.norm(pose[:,:,:2]-pose[:,:1,:2],axis=2).max(1)>=2).astype(float)
        assert all(np.isfinite(v).all() for v in stats.values())
        result.update({mode+"/"+k:v for k,v in stats.items()})
        print(city,seed,mode,stats["mean_error"].mean(),flush=True)
    np.savez(OUT/f"brake_{city}_{seed}.npz",**result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    path, seed, city = Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    assert seed in SEEDS and manifest()==json.loads(LOCK.read_text())
    layers = read_map(path)
    if city=="dev":
        train = read_replay("train")
        fit(load_student(layers,train["parent"],seed,"student"),train,seed)
    evaluate(layers,seed,city)
