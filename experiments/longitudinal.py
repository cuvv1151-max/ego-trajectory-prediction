"""Six future motion labels and historical-only input ablations."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from experiments.neighbor_attention import read, TRAIN, batch, SEEDS, DIR, digest, blend
from experiments.multicity_eval import load, load_student, read_map, stats, run, ROOT
from experiments.replay_policy import observations
from experiments.prepare_distill import logged_xy
from experiments.neighbor_loop import METRICS

CLASSES = ("hold_creep","start","accelerate","cruise","decelerate","stop")
MODES = ("student","ego","lead","multi")


def classify(speed,xy):
    peak = xy.norm(dim=-1).amax(-1)
    end = (xy[...,-1,:]-xy[...,-2,:]).norm(dim=-1)*2
    moving = torch.where(end<.5,5,torch.where(end-speed>1,2,torch.where(speed-end>1,4,3)))
    return torch.where(speed<.5,(peak>=2).long(),moving).long()


def inputs(raw,actors):
    x = torch.as_tensor(raw,dtype=torch.float32)
    a = torch.as_tensor(actors,dtype=torch.float32)
    speed = x[:,6:8].norm(dim=1)/x[:,11]
    ego = torch.cat([x[:,:8]/20,x[:,17:18]/10,x[:,18:19]/4,speed[:,None]/10],1)
    lead = x[:,[12,13,14,15,16,19,20]]/x.new_tensor([1,40,2,1,10,1,10])
    hist = torch.cat([ego,lead,a.flatten(1)],1).clamp(-4,4)
    return hist,speed


def prepare():
    for part in (*TRAIN,"dev"):
        d = load(part)
        raw,a = observations(d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],range(5))
        x,v = inputs(raw,a)
        c = read([part])
        np.testing.assert_array_equal(d["parent"],c["parent"])
        np.testing.assert_allclose(c["truth"],logged_xy(d["times"],d["poses"],4),atol=1e-5)
        torch.save(dict(split=digest(),x=x,v=v,y=classify(v,torch.from_numpy(c["truth"]))),
                   DIR/f"long_{part}.pt")


def data(parts):
    if not set(parts)<=set((*TRAIN,"dev")):
        raise ValueError(parts)
    packs = [torch.load(DIR/f"long_{i}.pt",weights_only=True,map_location="cpu") for i in parts]
    assert all(p["split"]==digest() for p in packs)
    return tuple(torch.cat([p[k] for p in packs]) for k in ("x","v","y"))


def select(x,mode):
    widths = {"ego":11,"lead":18,"multi":143}
    out = x.clone()
    out[:,widths[mode]:] = 0
    return out


def train(x,y,s):
    torch.manual_seed(s)
    net = nn.Sequential(nn.Linear(x.size(1),48),nn.SiLU(),nn.Linear(48,6))
    opt = torch.optim.AdamW(net.parameters(),lr=.01)
    for _ in range(150):
        loss = nn.functional.cross_entropy(net(x),y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def plan(p,z,speed,probs):
    # Fixed bonus in [0,1]. Same-class candidates preserve relative odds.
    bonus = probs.gather(1,classify(speed[:,None],p))
    return blend(p,(z+bonus).softmax(1))


class Policy:
    def __init__(self,student,net,variant):
        self.student,self.net,self.variant = student,net,variant

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        p,prior,obs = self.student.encode_candidates(pose,raw,actors)
        z = self.student.model(obs,prior)[0].logits
        x,v = inputs(raw,actors)
        return plan(p,z,v,self.net(select(x,self.variant)).softmax(1)).numpy()


def evaluate(path,s):
    assert s in SEEDS
    d,c = load("dev"),read(["dev"])
    assert set(read(TRAIN)["parent"]).isdisjoint(c["parent"])
    layers = read_map(path)
    rings = list(layers[1].values())+layers[2]
    student = load_student(layers,d["parent"],s,"student")
    tx,_,ty = data(TRAIN)
    x,v,y = data(["dev"])
    p,z,_,truth = batch(c,s)
    out = dict(split=digest(),T=d["T"],y=y.numpy())
    with np.load(ROOT/f"eval_dev_{s}.npz") as base:
        assert base["split"].item()==digest()
        np.testing.assert_array_equal(d["T"],base["T"])
        for k in METRICS:
            out["student/"+k] = base["student/"+k]
    out["student/ade"] = (blend(p,z.softmax(1))-truth).norm(dim=-1).mean(1).numpy()
    for m in MODES[1:]:
        net = train(select(tx,m),ty,s)
        torch.save(dict(mode=m,seed=s,split=digest(),state=net.state_dict()),DIR/f"long_{m}_{s}.pt")
        with torch.no_grad():
            prob = net(select(x,m)).softmax(1)
            out[m+"/pred"] = prob.argmax(1).numpy()
            out[m+"/ade"] = (plan(p,z,v,prob)-truth).norm(dim=-1).mean(1).numpy()
        trace = run(Policy(student,net,m),"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
        result = stats(trace,d,rings)
        for k in METRICS:
            out[m+"/"+k] = result[k]
        print(s,m,(out[m+"/pred"]==out["y"]).mean(),result["mean_error"].mean(),flush=True)
    np.savez(DIR/f"long_eval_{s}.npz",**out)


if __name__=="__main__":
    torch.set_num_threads(2)
    if sys.argv[1]=="prepare":
        prepare()
    else:
        evaluate(Path(sys.argv[1]),int(sys.argv[2]))
