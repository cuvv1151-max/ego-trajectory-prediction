"""Low-speed start probability diagnostics, no threshold selection."""
import torch
import numpy as np
from experiments.longitudinal import DIR, data, digest, SEEDS, MODES, select
from experiments.evaluate_multimodal import save


def auc(positive,negative):
    diff = positive[:,None]-negative[None,:]
    return ((diff>0).mean()+.5*(diff==0).mean())


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    x,v,y = data(["dev"])
    low = v<.5
    rows = []
    for m in MODES[1:]:
        for s in SEEDS:
            net = torch.nn.Sequential(torch.nn.Linear(x.size(1),48),torch.nn.SiLU(),torch.nn.Linear(48,6))
            item = torch.load(DIR/f"long_{m}_{s}.pt",weights_only=True,map_location="cpu")
            assert (item["mode"],item["seed"],item["split"])==(m,s,digest())
            net.load_state_dict(item["state"])
            logits = net(select(x,m))
            with np.load(DIR/f"long_eval_{s}.npz") as z:
                np.testing.assert_array_equal(z[m+"/pred"],logits.argmax(1).numpy())
            p = logits.softmax(1)[:,1].numpy()
            a,b = p[y.numpy()==1],p[y.numpy()==0]
            assert len(a)+len(b)==int(low.sum())
            rows.append([m,s,len(a),len(b),a.mean(),b.mean(),a.max(),auc(a,b)])
    save("longitudinal_start","mode seed starts holds start_mean hold_mean start_max auc",rows)


if __name__=="__main__":
    main()
