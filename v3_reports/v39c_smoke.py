"""CPU wiring check on eight training rows. No checkpoint or development labels."""
import csv
import json
import numpy as np
import torch

from src.models.v2_planner import batch, segment_table, mirror
from v3.prepare import POOL, ROOT, digest
from v3.temporal import TemporalDiffusion
from v39.attention import MapDiffusion
from v39.geometry import relations


def check():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    with (ROOT/"results/v39a_inputs.csv").open() as f:
        ref = next(x for x in csv.DictReader(f) if x["part"]=="train0")
    path, geom = POOL/"samples_train0.npz", POOL/"segments_boston.npz"
    if digest(path)!=ref["sample_sha"] or digest(geom)!=ref["map_sha"]:
        raise ValueError("V3.9a input mismatch")
    rows = np.arange(8)
    with np.load(path) as z:
        b = batch(z,rows,segment_table(geom))
        y = torch.from_numpy(z["target"][rows])
    b,y = mirror(b,y,torch.arange(len(rows))%2==1)
    model = MapDiffusion()
    model.set_scale(np.concatenate([y.numpy(),y.numpy()*[1,-1]]))
    opt = torch.optim.AdamW(model.parameters(),lr=1e-4)
    # The denoiser readout starts at zero, so upstream gradients need a second step.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model.loss(b,y).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    cross = model.encoder.cross
    gradients = [p.grad is not None and bool(p.grad.abs().sum()>0) for p in cross.parameters()]
    if not all(gradients):
        raise ValueError("Missing cross-attention gradient")
    model.eval()
    noise = torch.randn(len(rows),16,6,2)
    plans = model.sample(b,noise)
    if plans.shape!=(8,16,6,2) or not torch.isfinite(plans).all():
        raise ValueError("Invalid samples")
    torch.testing.assert_close(plans,model.sample(b,noise),rtol=0,atol=0)
    rel = relations(b)
    count = lambda m: sum(p.numel() for p in m.parameters())
    return dict(part="train0",rows=rows.tolist(),seed=17,device="cpu",
                baseline_params=count(TemporalDiffusion("attention")),params=count(model),
                added_params=count(cross),active=int(b["agent_mask"].sum()),
                matched=int(rel.matched.sum()),multi_segment=int((rel.valid.sum(-1)>1).sum()),
                cross_tensors_with_gradient=sum(gradients),steps=2,shape=list(plans.shape),
                repeated_sampling_equal=True)


if __name__=="__main__":
    result = json.dumps(check(),indent=2)+"\n"
    print(result)
    (ROOT/"results/v39c_smoke.json").write_text(result,encoding="utf8",newline="\n")
