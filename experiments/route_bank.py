"""Boston development route coverage and fixed scoring ablation."""
from pathlib import Path
import sys
import torch
import numpy as np
from src.features.route_bank import proposals, lengths_of
from experiments.bottleneck import metrics, labels, load, read, SEEDS, read_map, digest
from experiments.neighbor_attention import batch, blend, DIR
from experiments.intent_balance import Head
from experiments.longitudinal import inputs, classify, data
from experiments.multicity_eval import load_student, run, stats
from experiments.neighbor_loop import METRICS

MODES = ("student","arc4","map4","arc8","map8","intent8")


def bank(p,z,extra,n,bonus=None):
    order = z.argsort(1,descending=True)
    idx = torch.arange(len(p))[:,None]
    original = p[idx,order][:,:n]
    prior = z[idx,order][:,:n].log_softmax(1)
    alt = extra[:,:n]
    penalty = (alt-original).norm(dim=-1).mean(2)/2
    scores = torch.cat([prior,prior-penalty-np.log(3)],1)
    if bonus is not None:
        scores = scores+bonus
    return torch.cat([original,alt],1),scores


def score(p,z,extra,n,head=None,x=None,v=None):
    a,b = bank(p,z,extra,n)
    if head is not None:
        q = head(x,v)
        b = b+q.gather(1,classify(v[:,None],a))
    return a,b


class Policy:
    def __init__(self,net,layers,lengths,mode,head):
        self.net,self.layers,self.lengths,self.mode,self.head = net,layers,lengths,mode,head

    @torch.no_grad()
    def plan(self,mode,pose,raw,actors):
        p,prior,obs = self.net.encode_candidates(pose,raw,actors)
        z = self.net.model(obs,prior)[0].logits
        arc,mapped,_ = proposals(pose,p.numpy(),z.numpy(),self.layers,self.lengths)
        extra = torch.from_numpy(arc if self.mode=="arc8" else mapped)
        a,b = score(p,z,extra,4,self.head if self.mode=="intent8" else None,*inputs(raw,actors))
        return blend(a,b.softmax(1)).numpy()


@torch.no_grad()
def main(path,s):
    assert s in SEEDS
    torch.set_num_threads(2)
    c,d = read(["dev"]),load("dev")
    np.testing.assert_array_equal(c["parent"],d["parent"])
    layers = read_map(path)
    lengths = lengths_of(layers[0])
    p,z,_,truth = batch(c,s)
    x,v,_ = data(["dev"])
    item = torch.load(DIR/f"ib_sample_{s}.pt",weights_only=True,map_location="cpu")
    assert (item["seed"],item["method"],item["split"])==(s,"sample",digest())
    head = torch.nn.Sequential(torch.nn.Linear(11,48),torch.nn.SiLU(),torch.nn.Linear(48,6))
    head.load_state_dict({k[5:]:val for k,val in item["state"].items() if k.startswith("flat.")})
    def intent(x,v):
        return head(x[:,:11]).softmax(1)
    arc,mapped,count = proposals(d["poses"][:,4],p.numpy(),z.numpy(),layers,lengths)
    out = dict(T=d["T"],split=digest(),routes=count,arc=arc,mapped=mapped)
    for m in MODES:
        a,b = p,z
        if m!="student":
            extra = torch.from_numpy(arc if m.startswith("arc") else mapped)
            a,b = score(p,z,extra,2 if m.endswith("4") else 4,intent if m=="intent8" else None,x,v)
        for k,val in metrics(a,b,truth).items():
            out[m+"/"+k] = val.numpy()
        print(s,m,out[m+"/best"].mean(),out[m+"/blend"].mean(),flush=True)
    with np.load(DIR/f"long_eval_{s}.npz") as old:
        np.testing.assert_array_equal(old["T"],d["T"])
        assert old["split"].item()==digest()
        for k in METRICS:
            out["student/"+k] = old["student/"+k]
    dest = DIR/f"routes_{s}.npz"
    if "--resume" in sys.argv and dest.exists():
        with np.load(dest) as old:
            for k in out:
                np.testing.assert_array_equal(out[k],old[k])
            out.update(dict(old))
    np.savez(dest,**out)
    net = load_student(layers,d["parent"],s,"student")
    rings = list(layers[1].values())+layers[2]
    for m in ("map8","arc8","intent8"):
        if m+"/mean_error" in out:
            continue
        policy = Policy(net,layers,lengths,m,intent)
        trace = run(policy,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
        result = stats(trace,d,rings)
        for k in METRICS:
            out[m+"/"+k] = result[k]
        print(s,m,result["mean_error"].mean(),flush=True)
        np.savez(dest,**out)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
