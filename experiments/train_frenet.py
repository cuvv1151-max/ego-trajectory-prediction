"""Train only residual rankers on the recorded Pittsburgh histories."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from experiments.train_bc import histories
from experiments.replay_policy import observations
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from experiments.train_distill import load_student, blend
from experiments.evaluate_multimodal import save
from src.features.hdmap import read_map
from src.features.frenet import MODES, context


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(10))

    def forward(self,logits,pred,ctx):
        x = pred[:,:,-1,0]
        shorter = ((x.mean(1,keepdim=True)-x)/3).clamp(-3,3)
        return logits + (shorter * (ctx@self.weight)[:,None]).clamp(-1,1)


def prepare(d,layers):
    batches = []
    for ids in histories():
        args = (d["poses"][:,ids],d["times"][:,ids],d["boxes"],d["offsets"],ids)
        raw,_ = observations(*args)
        before = raw.copy()
        batches.append(context(raw,*args,layers))
        np.testing.assert_array_equal(raw,before)
    with np.load(OUT/"corridor_initial_train.npz") as z:
        np.testing.assert_array_equal(z["idx"],d["idx"])
        np.testing.assert_array_equal(batches[0][:,0,0]>0,z["info"][:,0]>0)
    return torch.from_numpy(np.concatenate(batches))


def train(path):
    torch.set_num_threads(3)
    layers = read_map(path)
    d = read_replay("train")
    ctx = prepare(d,layers)
    keep = ctx[:,0,0]>0
    rows = []
    for seed in SEEDS:
        pack = torch.load(OUT/f"distill_data_{seed}.pt",weights_only=True,map_location="cpu")
        assert (pack["digest"],pack["seed"]) == (verified(),seed)
        np.testing.assert_array_equal(pack["idx"].numpy(),d["idx"])
        obs,prior,pred,_,truth = pack["data"]
        student = load_student(layers,d["parent"],seed,"student")
        with torch.no_grad():
            logits = student.model(obs[keep],prior[keep])[0].logits
        for j,mode in enumerate(MODES):
            head = Head()
            opt = torch.optim.Adam(head.parameters(),lr=.03)
            for step in range(101):
                scores = head(logits,pred[keep],ctx[keep,j])
                plan = blend(pred[keep],scores.softmax(1))
                ade = (plan-truth[keep]).norm(dim=-1).mean()
                if step in (0,100):
                    rows.append([seed,mode,step,len(ctx),int(keep.sum()),int(keep.view(7,-1).any(0).sum()),ade.item()])
                    print(rows[-1],flush=True)
                if step==100:
                    break
                loss = ade + .001 * head.weight.square().sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.save(dict(mode=mode,seed=seed,digest=verified(),state=head.state_dict()),
                       OUT/f"frenet_head_{mode}_{seed}.pt")
    save("frenet_training","seed mode step anchors eligible episodes ade",rows)


if __name__=="__main__":
    train(Path(sys.argv[1]))
