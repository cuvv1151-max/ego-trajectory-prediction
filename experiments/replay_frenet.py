"""Replay both trained corrections without changing the student inputs."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.train_frenet import Head, MODES, OUT, SEEDS, verified, context, load_student, blend
from experiments.holdout import LOCK, manifest
from experiments.closed_loop import run
from experiments.braking import episodes
from experiments.evaluate_loop import align, measure
from src.features.hdmap import read_map


class Policy:
    def __init__(self,student,layers,head,j):
        self.student,self.layers,self.head,self.j = student,layers,head,j
        self.active = []

    def observe(self,*args):
        self.ctx = torch.from_numpy(context(*args,self.layers)[:,self.j])
        self.active.append(self.ctx[:,0].numpy()>0)

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        pred,prior,obs = self.student.encode_candidates(pose,raw,actors)
        logits = self.student.model(obs,prior)[0].logits
        return blend(pred,self.head(logits,pred,self.ctx).softmax(1)).numpy()


def evaluate(path,city,seed):
    torch.set_num_threads(3)
    assert seed in SEEDS and manifest()==json.loads(LOCK.read_text())
    d = episodes(city)
    with np.load(OUT/"train.npz") as z:
        for k in ("parent","T"):
            assert set(z[k]).isdisjoint(d[k])
    layers = read_map(path)
    student = load_student(layers,d["parent"],seed,"student")
    for j,mode in enumerate(MODES):
        file = OUT/f"frenet_head_{mode}_{seed}.pt"
        pack = torch.load(file,weights_only=True,map_location="cpu")
        assert (pack["mode"],pack["seed"],pack["digest"])==(mode,seed,verified())
        head = Head()
        head.load_state_dict(pack["state"])
        policy = Policy(student,layers,head.eval(),j)
        trace = run(policy,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],
                    lead_hook=policy.observe)
        active = np.stack(policy.active)
        assert len(active)==12
        with np.load(OUT/f"corridor_initial_{city}.npz") as z:
            np.testing.assert_array_equal(d["idx"],z["idx"])
            np.testing.assert_array_equal(active[0],z["info"][:,0]>0)
        pose = align(trace,d["times"][:,4:])
        stats = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],list(layers[1].values())+layers[2],trace)
        stats["reaches_2m"] = (np.linalg.norm(pose[:,:,:2]-pose[:,:1,:2],axis=2).max(1)>=2).astype(float)
        assert all(np.isfinite(v).all() for v in stats.values())
        print(city,seed,mode,stats["mean_error"].mean(),flush=True)
        np.savez(OUT/f"corrected_{mode}_{city}_{seed}.npz",idx=d["idx"],trace=trace,active=active,
                 checkpoint=hashlib.sha256(file.read_bytes()).hexdigest(),**stats)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
