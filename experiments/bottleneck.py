"""Development only. Future poses are used for metrics and labels only."""
import sys
from pathlib import Path
import torch
import numpy as np
from experiments.neighbor_attention import read, groups, SEEDS, digest, paired, save
from experiments.multicity_eval import ROOT, load, load_student, read_map, run, align
from experiments.replay_policy import observations
from experiments.prepare_distill import logged_xy


def mask(raw, actors, mode):
    x,a = raw.copy(),actors.copy()
    if mode in ("no_lead","no_traffic"):
        x[:,12:17] = 0
        x[:,19:21] = 0
    if mode in ("no_tracks","no_traffic"):
        a.fill(0)
    return x,a


def metrics(p,z,y):
    dist = (p-y[:,None]).norm(dim=-1)
    ade = dist.mean(-1)
    top = ade[torch.arange(len(p)),z.argmax(1)]
    plan = (p*z.softmax(1)[:,:,None,None]).sum(1)
    err = (plan-y).norm(dim=-1)
    best = ade.min(1).values
    fde = dist[:,:,-1].min(1).values
    return dict(blend=err.mean(1),top=top,best=best,regret=top-best,
                gap=err.mean(1)-best,fde=err[:,-1],minfde=fde,miss=(fde>2).float())


def labels(d,c):
    g = groups(c)
    p,t = d["poses"],d["times"]
    speed = lambda i,j: np.linalg.norm(p[:,j,:2]-p[:,i,:2],axis=1)/(t[:,j]-t[:,i])
    g["stop"] = (speed(3,4)>=1)&(speed(29,34)<.5)
    g["turn"] = (np.abs(np.angle(np.exp(1j*(p[:,34,2]-p[:,4,2]))))>=np.pi/6)
    g["slow_straight"] = g["slowing"]&~g["turn"]
    g["other"] = ~(g["turn"]|g["slowing"]|g["start"]|g["hold"]|g["multi"]|g["stop"])
    remaining = g["all"].copy()
    for key in ("turn","stop","slowing","start","hold","multi","other"):
        g["exclusive_"+key] = remaining & g[key]
        remaining &= ~g[key]
    assert not remaining.any()
    return g


@torch.no_grad()
def main(path):
    torch.set_num_threads(2)
    d,c = load("dev"),read(["dev"])
    np.testing.assert_array_equal(d["parent"],c["parent"])
    np.testing.assert_allclose(logged_xy(d["times"],d["poses"],4),c["truth"],atol=1e-5)
    layers = read_map(path)
    h,t = d["poses"][:,:5],d["times"][:,:5]
    x,a = observations(h,t,d["boxes"],d["offsets"],range(5))
    y = torch.from_numpy(c["truth"])
    runs = {}
    for s in SEEDS:
        net = load_student(layers,d["parent"],s,"student")
        for mode in ("full","no_lead","no_tracks","no_traffic"):
            p,prior,obs = net.encode_candidates(h[:,-1],*mask(x,a,mode))
            z = net.model(obs,prior)[0].logits
            scores = metrics(p,z,y)
            if mode=="full":
                torch.testing.assert_close(p,torch.from_numpy(c[f"pred{s}"]))
                torch.testing.assert_close(z,torch.from_numpy(c[f"logits{s}"]))
                r = {k:v.numpy() for k,v in scores.items()}
            else:
                r[mode] = scores["blend"].numpy()-r["blend"]
        print(s,p.shape,r["blend"].mean(),r["no_traffic"].mean(),flush=True)
        with np.load(ROOT/f"eval_dev_{s}.npz") as base:
            assert base["split"].item()==digest()
            np.testing.assert_array_equal(base["T"],d["T"])
            r["loop"] = base["student/mean_error"]
        # Empty actor frames at every tick, unchanged recorded ego targets.
        trace = run(net,"greedy",h,t,d["boxes"][:0],np.zeros_like(d["offsets"]))
        pose = align(trace,d["times"][:,4:])
        r["loop_delta"] = np.linalg.norm(pose[:,1:,:2]-d["poses"][:,5:,:2],axis=2).mean(1)-r["loop"]
        for k,v in r.items():
            assert np.isfinite(v).all()
            runs.setdefault(k,[]).append(v)
    report(d,labels(d,c),runs,p.shape[1])


def report(d,g,runs,K):
    avg = {k:np.mean(v,axis=0,dtype=float) for k,v in runs.items()}
    rows,pairs,cases = [],[],[]
    for label,m in g.items():
        if not m.any():
            continue
        ids = d["parent"][m]
        for j,s in enumerate((*SEEDS,"mean")):
            v = avg if s=="mean" else {k:u[j] for k,u in runs.items()}
            rows.append([label,s,K,m.sum(),len(set(ids)),v["blend"][m].sum()/v["blend"].sum(),
                         *[u[m].mean() for u in v.values()]])
        for k in ("gap","regret","no_lead","no_tracks","no_traffic","loop_delta"):
            pairs.append([label,k,*paired(avg[k][m],ids)])
    for i in np.argsort(-avg["blend"])[:30]:
        cases.append([str(d["T"][i])[:12],"|".join(k for k in g if g[k][i]),*[v[i] for v in avg.values()]])
    save("bottleneck_scores","subset seed K n drives share "+" ".join(avg),rows)
    save("bottleneck_pairs","subset metric delta lo hi negative_drives",pairs)
    save("bottleneck_cases","token tags "+" ".join(avg),cases)


if __name__=="__main__":
    main(Path(sys.argv[1]))
