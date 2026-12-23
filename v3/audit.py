"""Only the two existing development caches. No optimiser, no test logs."""
import json
from pathlib import Path
import numpy as np
import torch

from src.models.v2_planner import batch, segment_table
from src.models.v2_diffusion import DiffusionPlanner
from v3.temporal import TemporalDiffusion

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/v2"


def run(city):
    if city not in ("boston", "singapore"):
        raise ValueError(city)
    table = segment_table(DATA/f"segments_{city}.npz")
    with np.load(DATA/f"samples_{city}.npz") as f:
        if str(f["segments_sha256"]) != table.sha256:
            raise ValueError("Map table mismatch")
        s = {k: f[k] for k in f.files}
    mask = s["agent_mask"]
    if not np.array_equal(mask, s["agents"][:, :, -1, 6] > .5):
        raise ValueError("Current-agent mask drift")
    if not (np.all(np.diff(s["times"], axis=1)>0) and np.allclose(s["times"][:,-1],0)):
        raise ValueError("Unexpected time grid")
    count = mask.sum(1)
    hist = s["agents"][...,6][mask].sum(1)
    rows = np.argsort(count, kind="stable")[np.linspace(0, len(count)-1, 8, dtype=int)]
    b = batch(s, rows, table)
    summary = dict(clips=len(s["T"]), drives=len(set(s["parent"])), rows=len(count),
                   empty=int((count==0).sum()), multi=int((count>=2).sum()),
                   mean_neighbors=float(count.mean()), at_limit=int((count==mask.shape[1]).sum()),
                   observed_frames=np.bincount(hist.astype(int), minlength=6)[1:].tolist(),
                   partial_fraction=float((hist<5).mean()), checks={})
    moving = count[s["speed"].astype(np.float32) >= 2/3]
    summary["diffusion_speed_proxy"] = dict(
        rows=len(moving), empty=int((moving == 0).sum()),
        multi=int((moving >= 2).sum()), mean_neighbors=float(moving.mean()))
    for mode in ("flat", "mean", "attention"):
        torch.manual_seed(17)
        model = DiffusionPlanner() if mode=="flat" else TemporalDiffusion(mode)
        model.eval()
        with torch.no_grad():
            plans = model.sample(b, torch.randn(len(rows),16,6,2))
        if plans.shape!=(8,16,6,2) or not torch.isfinite(plans).all():
            raise ValueError("Invalid output")
        summary["checks"][mode] = dict(parameters=sum(p.numel() for p in model.parameters()),
                                       shape=list(plans.shape), finite=True)
    return summary


if __name__ == "__main__":
    torch.set_num_threads(3)
    result = {city: run(city) for city in ("boston","singapore")}
    text = json.dumps(result, indent=2)
    (ROOT/"results/v3_history_audit.json").write_text(text+"\n", encoding="utf8")
    print(text)

