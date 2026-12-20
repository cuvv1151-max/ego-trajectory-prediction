"""V3.9b. Compare stored batches with reconstructed, logged Boston contexts."""
import csv
import numpy as np
import torch
from scipy.spatial import cKDTree

from src.datasets.scene_context import MapIndex, scene_tokens, map_tokens
from src.datasets.v2_samples import TICKS, logged_context
from src.models.v2_planner import batch, mirror
from v3.prepare import ROOT, POOL, digest
from v3_reports.v39a_inputs import links
from v39.geometry import relations


def check():
    torch.set_num_threads(2)
    with (ROOT/"results/v39a_inputs.csv").open() as f:
        ref = next(x for x in csv.DictReader(f) if x["part"]=="boston")
    sample, table = POOL/"samples_boston.npz", POOL/"segments_boston.npz"
    if digest(sample)!=ref["sample_sha"] or digest(table)!=ref["map_sha"]:
        raise ValueError("V3.9a cache drift")
    with np.load(table) as z:
        idx = MapIndex(z["points"], z["heading"], z["key"], z["group"],
                       cKDTree(z["points"].reshape(-1,2)))
    with np.load(ROOT/"artifacts/v3/v38j/pilot.npz") as z:
        raw = {k:z[k] for k in ("ids","boxes","offsets","poses","times")}
    ids = raw["ids"]
    if len(np.unique(ids))!=64 or ids.shape!=(64,) or ids.min()<0 or ids.max()>=int(ref["clips"]):
        raise ValueError("Pilot IDs")
    with np.load(sample) as z:
        fields = ("ego","times","speed","agents","agent_mask","segments","pose","lane_flags")
        data = {k:z[k] for k in fields}
    if tuple(TICKS) != tuple(range(0,31,5)):
        raise ValueError("Unexpected schedule")
    for t,tick in enumerate(TICKS):
        rows = ids + t*int(ref["clips"])
        cached = batch(data,rows,idx,trim=False)
        ctx = logged_context(raw,tick)
        a, m = scene_tokens(ctx), map_tokens(ctx,idx)
        live = dict(agents=torch.from_numpy(a.agents), agent_mask=torch.from_numpy(a.mask),
                    lanes=torch.from_numpy(m.lanes), lane_mask=torch.from_numpy(m.mask))
        np.testing.assert_array_equal(data["segments"][rows],m.segments)
        for k in live:
            torch.testing.assert_close(cached[k],live[k],rtol=0,atol=0)
        out = relations(cached)
        for left,right in zip(out,relations(live,chunk=5),strict=True):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        flipped,_ = mirror(cached,torch.zeros(len(ids),6,2),torch.ones(len(ids),dtype=torch.bool))
        alt = relations(flipped)
        torch.testing.assert_close(out.valid,alt.valid)
        torch.testing.assert_close(out.features*torch.tensor([1,-1,1,-1]),alt.features,rtol=0,atol=0)
        i,j = np.nonzero(a.mask)
        _,ok,multi = links(a.agents[i,j,-1],m.lanes[i],m.segments[i],idx.key)
        np.testing.assert_array_equal(out.matched.numpy()[i,j],ok)
        valid = out.valid.numpy()[i,j]
        keys = m.keys[i]
        distinct = (valid & (keys!=keys[np.arange(len(i)),valid.argmax(1),None])).any(1)
        np.testing.assert_array_equal(distinct,multi)
        yield [tick,len(ids),len(i),int(ok.sum()),int(multi.sum()),int(valid.sum())]


if __name__ == "__main__":
    results = list(check())
    print(results)
    with (ROOT/"results/v39b_parity.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("tick rows active_agents matched_agents multiple_keys segment_pairs".split())
        w.writerows(results)
