"""V3.8d. Offline matched-actor audit at the first active development decision."""
import numpy as np

from src.models.bicycle import world_plan
from v3_reports.v38_draws import CITIES, OUT, SEEDS, r, initial, observed_traffic
from v3_reports.v38_oracle import inputs, select, write

H = np.arange(1, 7) * .5


def align(times, frames, boxes, ids):
    """Match a clip's current actors. Missing or wide brackets remain NaN."""
    out = np.full((len(ids), 6, 5), np.nan)
    if not len(ids):
        return out
    order = np.argsort(ids)
    pos = order[np.searchsorted(ids[order], boxes[:, 0]).clip(max=len(ids)-1)]
    keep = ids[pos] == boxes[:, 0]
    i, j = pos[keep], frames[keep]
    if len(np.unique(i*len(times)+j)) != len(i):
        raise ValueError("Duplicate observation")
    grid = np.full((len(ids), len(times)), -1)
    grid[i, j] = np.flatnonzero(keep)
    left = np.maximum.accumulate(np.where(grid >= 0, np.arange(len(times)), -1), 1)
    right = np.minimum.accumulate(np.where(grid >= 0, np.arange(len(times)), len(times))[:, ::-1], 1)[:, ::-1]
    lo = left[:, np.searchsorted(times, H, side="right")-1]
    hi = right[:, np.searchsorted(times, H)]
    a, b = np.where((lo >= 0) & (hi < len(times)))
    l, u = lo[a, b], hi[a, b]
    dt = times[u]-times[l]
    weight = np.divide(H[b]-times[l], dt, out=np.zeros(len(dt)), where=dt > 0)
    start = boxes[grid[a, l], 1:6].astype(float)
    diff = boxes[grid[a, u], 1:6]-start
    diff[:, 2] = np.angle(np.exp(1j*diff[:, 2]))
    out[a, b] = start + weight[:, None]*diff
    out[a[dt > .21], b[dt > .21]] = np.nan
    return out


def traffic(d, ids):
    ctx = initial(d)
    ep, boxes, vel = observed_traffic(ctx, ctx.times)
    lookup = np.full(len(ctx.state), -1)
    lookup[ids] = np.arange(len(ids))
    mask = lookup[ep] >= 0
    ep = lookup[ep[mask]]
    cv = np.repeat(boxes[mask, None].astype(float), 6, 1)
    cv[:, :, :2] += vel[mask, None]*H[None, :, None]
    logs = []
    for idx in ids:
        offsets = d["offsets"][65*idx+4:65*idx+66]
        rows = d["boxes"][offsets[0]:offsets[-1]]
        frames = np.repeat(np.arange(61), np.diff(offsets))
        now = rows[frames == 0]
        logs.append(align(d["times"][idx, 4:], frames, rows, now[:, 0]))
    log = np.concatenate(logs)
    assert log.shape == cv.shape
    return ep, cv, log


def compare(pose, draws, ep, cv, log):
    n, k = draws.shape[:2]
    xy = world_plan(np.repeat(pose, k, 0), draws.reshape(-1, 6, 2)).reshape(n,k,6,2)
    delta = np.diff(xy, axis=2, prepend=np.broadcast_to(pose[:,None,None,:2], (n,k,1,2)))
    yaw = np.where(np.linalg.norm(delta, axis=-1) > .05,
                   np.arctan2(delta[...,1], delta[...,0]), pose[:,None,None,2])
    ego = np.concatenate([xy, yaw[...,None]], -1)
    risk = np.zeros((2,n,k,6), bool)
    counts = np.zeros((4,n,6), np.int64)
    for i in range(0, len(ep), 512):
        sl = slice(i, i+512)
        ix = ep[sl]
        valid = np.isfinite(log[sl,None,:,0])
        def hits(box):
            return r.mpc.overlaps(ego[ix], box, r.mpc.LENGTH, r.mpc.WIDTH)
        pred = hits(cv[sl,None])
        ref = hits(np.where(valid[...,None], log[sl,None], cv[sl,None]))
        for dst, hit in zip(risk, (pred, ref)):
            np.logical_or.at(dst, ix, hit)
        for dst, hit in zip(counts, (pred & ref & valid, pred & ~ref, ~pred & ref, pred & ~valid)):
            np.add.at(dst, ix, hit.sum(1))
    return risk, counts


def interval(num, den, weights):
    a, b = weights @ num, weights @ den
    if not den.sum():
        return [""]*3
    return [num.sum()/den.sum(), *np.quantile(a[b>0]/b[b>0], [.025,.975])]


def audit(city, horizons, scores, flips):
    d = r.load(city)
    ids, truth, _ = inputs(city, d)
    ep, cv, log = traffic(d, ids)
    err = np.linalg.norm(cv[:,:,:2]-log[:,:,:2], axis=-1)
    _, group = np.unique(d["parent"][ids], return_inverse=True)
    g = int(group.max()+1)
    weights = np.random.default_rng(3804).multinomial(g, np.ones(g)/g, size=2000)
    def ci(x, y):
        return interval(np.bincount(group,x), np.bincount(group,y), weights)
    pooled = {"m2": [], "d3": []}
    totals = np.zeros((4,len(ids),6), np.int64)
    print(city, len(ids), g, len(ep), flush=True)
    for seed in SEEDS:
        with np.load(OUT/f"{city}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"], d["T"])
            np.testing.assert_array_equal(z["ids"], ids)
            draws, a, b, road, cars = (z[k] for k in ("draws","map_cost","traffic_cost","road","cars"))
        risk, counts = compare(d["poses"][ids,4,:3], draws, ep, cv, log)
        totals += counts
        np.testing.assert_allclose(risk[0].sum(2), b, rtol=0, atol=1e-6)
        original = select(draws,a,b,road,cars)
        revised = select(draws,a,(a+6*risk[1].mean(2))-a,road,cars)
        ade = np.linalg.norm(draws-truth[ids,None],axis=-1).mean(2)
        ix = np.arange(len(ids))
        for arm in ("m2","d3"):
            old, new = original[arm], revised[arm]
            changed = old != new
            delta = ade[ix,new]-ade[ix,old]
            pooled[arm].append((changed,delta,ade[ix,old]))
            scores.append([city,seed,arm,len(ids),g,changed.sum(),(delta<0).sum(),(delta>0).sum(),
                           ade[ix,old].mean(),*ci(delta,np.ones(len(ids)))])
            for i in ix[changed]:
                flips.append([city,seed,arm,ids[i],old[i],new[i],delta[i],
                              *risk[:,i,old[i]].sum(1),*risk[:,i,new[i]].sum(1)])
        print(city,seed,"verified",flush=True)
    for arm, rows in pooled.items():
        changed, delta, base = [np.stack(x) for x in zip(*rows)]
        scores.append([city,"pooled",arm,changed.size,g,changed.sum(),(delta<0).sum(),
                       (delta>0).sum(),base.mean(),*ci(delta.mean(0),np.ones(len(ids)))])
    for j, h in enumerate(H):
        e = err[:,j]
        tp, fp, fn, missing = totals[:,:,j]
        horizons.append([city,h,len(e),np.isnan(e).sum(),np.nanmean(e),np.nanpercentile(e,90),
                         tp.sum(),fp.sum(),fn.sum(),missing.sum(),np.count_nonzero(fp),np.count_nonzero(fn),*ci(fp,tp+fp),*ci(fn,tp+fn)])


def main():
    r.torch.set_num_threads(2)
    horizons, scores, flips = [], [], []
    for city in CITIES:
        audit(city,horizons,scores,flips)
    write("v38d_horizons.csv","city seconds actors missing mean_m p90_m tp fp fn unknown_hits fp_clips fn_clips false_share lo hi miss_share miss_lo miss_hi",horizons)
    write("v38d_scores.csv","city seed arm clips drives changed better worse original_ade delta_ade lo hi",scores)
    write("v38d_flips.csv","city seed arm clip old new delta_ade old_cv old_ref new_cv new_ref",flips)


if __name__ == "__main__":
    main()
