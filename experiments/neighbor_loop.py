"""Six-second nonreactive Boston development replay."""
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.neighbor_attention import Interaction, MODES, SEEDS, DIR, digest, read, report
from experiments.multicity_eval import load, load_student, read_map, simulate, stats, ROOT
from src.features.neighbors import tokens

METRICS = ("mean_error","final_error","off_map","overlap","reaches_2m")


class Policy:
    def __init__(self,net,head,layers):
        self.net,self.head,self.layers = net,head,layers
        self.active = []

    def observe(self,*args):
        ctx,_ = tokens(*args,self.layers)
        self.x = torch.from_numpy(ctx)
        self.active.append(ctx[:,0,0]>0)

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        p,prior,obs = self.net.encode_candidates(pose,raw,actors)
        return self.head(p,self.net.model(obs,prior)[0].logits,self.x).numpy()


def replay(path,s):
    torch.set_num_threads(2)
    d = load("dev")
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    net = load_student(layers,d["parent"],s,"student")
    with np.load(ROOT/f"eval_dev_{s}.npz") as z:
        np.testing.assert_array_equal(z["T"],d["T"])
        assert z["split"].item()==digest()
        data = {"student/"+k:z["student/"+k] for k in METRICS}
    for m in MODES[1:]:
        item = torch.load(DIR/f"{m}_{s}.pt",weights_only=True,map_location="cpu")
        assert (item["mode"],item["seed"],item["split"])==(m,s,digest())
        head = Interaction(m)
        head.load_state_dict(item["state"])
        trace,active = simulate(Policy(net,head.eval(),layers),d)
        np.testing.assert_array_equal(active[0],read(["dev"])["ctx"][:,0,0]>0)
        values = stats(trace,d,rings)
        for k in METRICS:
            data[m+"/"+k] = values[k]
        print(s,m,values["mean_error"].mean(),flush=True)
    np.savez(DIR/f"loop{s}.npz",**data,split=digest(),parent=d["parent"])


def summarize():
    dev = read(["dev"])
    runs = {k:{m:[] for m in MODES} for k in METRICS}
    for s in SEEDS:
        with np.load(DIR/f"loop{s}.npz") as z:
            assert z["split"].item()==digest()
            np.testing.assert_array_equal(z["parent"],dev["parent"])
            for k in METRICS:
                for m in MODES:
                    runs[k][m].append(z[m+"/"+k])
    report("neighbors_loop",dev,runs)


if __name__=="__main__":
    if len(sys.argv)==1:
        summarize()
    else:
        replay(Path(sys.argv[1]),int(sys.argv[2]))
