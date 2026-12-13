"""Development-only sensitivity check. No changes to saved weights."""
import argparse
import numpy as np
import torch
from experiments.bottleneck import labels, load, metrics, read, SEEDS, paired, save


def sweep(temperatures):
    if any(not np.isfinite(t) or t<=0 for t in temperatures):
        raise ValueError("Temperature must be finite and positive")
    c = read(["dev"])
    d = load("dev")
    np.testing.assert_array_equal(c["parent"],d["parent"])
    g = labels(d,c)
    y = torch.from_numpy(c["truth"])
    rows = []
    for t in sorted(set([1.,*temperatures])):
        trial,base = [],[]
        for s in SEEDS:
            p,z = (torch.from_numpy(c[f"{k}{s}"]) for k in ("pred","logits"))
            trial.append(metrics(p,z/t,y)["blend"].numpy())
            base.append(metrics(p,z,y)["blend"].numpy())
        v = np.mean(trial,axis=0,dtype=float)
        diff = v-np.mean(base,axis=0,dtype=float)
        for name in ("all","start","slowing","hold","turn","multi"):
            m = g[name]
            rows.append([t,name,m.sum(),v[m].mean(),*paired(diff[m],c["parent"][m])])
            print(t,name,round(v[m].mean(),6),round(diff[m].mean(),6))
    save("bottleneck_temperature","temperature subset n ade delta lo hi negative_drives",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--temps",type=float,nargs="+",default=[.5,.75,1.25,1.5,2.])
    torch.set_num_threads(2)
    sweep(parser.parse_args().temps)
