"""Boston train and development only, one history per scene."""
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.multicity_split import ROOT, TRAIN, load, digest, audit
from experiments.multicity_train import observations, logged_xy, load_student, SEEDS, read_map
from experiments.corridor import masks
from src.features.neighbors import tokens

DIR = ROOT/"neighbors"


@torch.no_grad()
def cache(part,layers):
    if part not in (*TRAIN,"dev"):
        raise ValueError(part)
    d = load(part)
    args = d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],list(range(5))
    raw,actors = observations(*args)
    ctx,a = tokens(raw,*args,layers)
    print(part,len(a),a.sum(0),flush=True)
    groups = masks(d)
    data = dict(split=digest(),parent=d["parent"],ctx=ctx,audit=a,
                truth=logged_xy(d["times"],d["poses"],4).astype(np.float32),
                **{k:groups[k] for k in ("slowing","start","hold")})
    for s in SEEDS:
        net = load_student(layers,d["parent"],s,"student")
        pred,prior,obs = net.encode_candidates(args[0][:,-1],raw,actors)
        data[f"pred{s}"] = pred.numpy()
        data[f"logits{s}"] = net.model(obs,prior)[0].logits.numpy()
    np.savez(DIR/f"{part}.npz",**data)


if __name__=="__main__":
    torch.set_num_threads(2)
    DIR.mkdir(exist_ok=True)
    layers = read_map(Path(sys.argv[1]))
    audit((*TRAIN,"dev"))
    for part in ("dev",*TRAIN):
        cache(part,layers)
