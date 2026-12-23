"""V3.8e. History-only motion alternatives on the V3.8d candidate set."""
import csv

import numpy as np

from src.models import mpc_hold
from v3.status import ROOT
from v3_reports.v38_motion import (H, OUT, CITIES, SEEDS, initial, inputs, traffic,
                                   compare, interval, select, write, r)


def tracks(ctx, ep):
    """Join the four past observations by clip and vehicle, in current row order."""
    def rows(j):
        clips, ix = r.mpc.frame_rows(ctx.offsets, np.full(len(ctx.times), ctx.frames[j]))
        boxes = ctx.boxes[ix]
        key = clips * 10**7 + boxes[:, 0].astype(np.int64)
        if len(np.unique(key)) != len(key):
            raise ValueError("Duplicate vehicle key")
        return clips, key, boxes[:, 1:4]

    clips, key, now = rows(4)
    np.testing.assert_array_equal(clips, ep)
    hist = np.full((len(ep), 5, 3), np.nan)
    hist[:, 4] = now
    for j in range(4):
        _, prev, xy = rows(j)
        if len(prev):
            order = prev.argsort()
            pos = order[np.searchsorted(prev[order], key).clip(max=len(prev)-1)]
            hit = prev[pos] == key
            hist[hit, j] = xy[pos[hit]]
    return hist


def forecasts(hist, times, boxes, vel, speed, acc):
    # The intercept is anchored at the observed center for every model.
    if times.shape != hist.shape[:2] or times.shape[1] != 5:
        raise ValueError("Expected five observation times")
    if np.any(np.diff(times, axis=1) <= 0) or np.any(times[:, -1] != 0):
        raise ValueError("Invalid history clock")
    np.testing.assert_array_equal(hist[:, -1], boxes[:, :3])
    cv = np.repeat(boxes[:, None].astype(float), 6, axis=1)
    cv[:, :, :2] += vel[:, None] * H[:, None]
    norm = np.linalg.norm(vel, axis=1)
    moving = norm >= .5
    ca = cv.copy()
    distance = mpc_hold.travel(speed, acc, H)
    unit = vel / np.maximum(norm[:, None], 1e-9)
    ca[moving, :, :2] = boxes[moving, None, :2] + unit[moving, None]*distance[moving, :, None]

    # Estimate yaw rate from the observed planning history. Integrate on a circular arc.
    lag = (times <= -.499).sum(1)-1
    i = np.arange(len(vel))
    turn = hist[:, -1, 2] - hist[i, lag, 2]
    dt = -times[i, lag]
    good = moving & (lag >= 0) & np.isfinite(turn)
    rate = np.zeros(len(i))
    rate[good] = np.clip(np.angle(np.exp(1j*turn[good])) / dt[good], -.6, .6)
    half = rate[:, None]*H/2
    angle = half + (rate*np.maximum(dt, 0)/2)[:, None]
    v = (vel[:, 0]+1j*vel[:, 1])[:, None]
    arc = v * H * np.sinc(half/np.pi) * np.exp(1j*angle)
    ctrv = cv.copy()
    ctrv[:, :, :2] = boxes[:, None, :2] + np.stack([arc.real, arc.imag], -1)
    ctrv[:, :, 2] += 2*half

    valid = np.isfinite(hist[:, :, :2]).all(2)
    t = np.where(valid, times, 0.)
    y = np.where(valid[:, :, None], hist[:, :, :2]-boxes[:, None, :2], 0.)
    enough = valid.sum(1) >= 3
    slope = (t[:, :, None]*y).sum(1)/np.maximum((t*t).sum(1)[:, None], 1e-12)
    reg = cv.copy()
    reg[enough, :, :2] = boxes[enough, None, :2]+slope[enough, None]*H[:, None]

    models = dict(cv=cv, ca=ca, ctrv=ctrv, regression=reg)
    gate = np.select([moving & (np.abs(rate) >= .1), moving & (np.abs(acc) >= .8),
                      enough & ~moving], ["ctrv", "ca", "regression"], default="cv")
    hybrid = cv.copy()
    for name, values in models.items():
        hybrid[gate == name] = values[gate == name]
    models["hybrid"] = hybrid
    if not all(np.isfinite(x).all() for x in models.values()):
        raise ValueError("Invalid forecast")
    return models, gate


def run(city, horizons, scores, cases):
    d = r.load(city)
    ids, truth, _ = inputs(city, d)
    ctx = initial(d)
    ep, box, vel, speed, acc, _ = mpc_hold.Traffic(ctx.boxes, ctx.offsets, ctx.times).motion(0)
    keep = np.isin(ep, ids)
    hist = tracks(ctx, ep)[keep]
    models, gate = forecasts(hist, ctx.times[ep[keep]], box[keep], vel[keep], speed[keep], acc[keep])
    idx, cv, log = traffic(d, ids)
    np.testing.assert_array_equal(ids[idx], ep[keep])
    np.testing.assert_allclose(models["cv"], cv, atol=1e-9, rtol=0)
    _, group = np.unique(d["parent"][ids], return_inverse=True)
    g = int(group.max()+1)
    w = np.random.default_rng(3805).multinomial(g, np.ones(g)/g, size=2000)
    with (ROOT/"results/v38d_horizons.csv").open() as f:
        reference = [x for x in csv.DictReader(f) if x["city"] == city]
    counts = {k: np.zeros((4, 6), dtype=int) for k in models}
    metrics = {(k, arm): [] for k in models for arm in ("m2", "d3")}
    ix = np.arange(len(ids))
    for seed in SEEDS:
        with np.load(OUT/f"{city}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["T"], d["T"])
            draws, a, b, road, cars = (z[k] for k in ("draws","map_cost","traffic_cost","road","cars"))
        orig = select(draws, a, b, road, cars)
        ade = np.linalg.norm(draws-truth[ids,None], axis=-1).mean(2)
        for name, pred in models.items():
            risks, cnt = compare(d["poses"][ids,4,:3], draws, idx, pred, log)
            counts[name] += cnt.sum(1)
            cost = (a+6*risks[0].mean(2))-a
            picks = select(draws, a, cost, road, cars)
            if name == "cv":
                np.testing.assert_allclose(cost, b, atol=1e-6, rtol=0)
            for arm in ("m2", "d3"):
                old, new = orig[arm], picks[arm]
                if name == "cv":
                    np.testing.assert_array_equal(old, new)
                delta = ade[ix,new]-ade[ix,old]
                metrics[name,arm].append((old != new, delta, ade[ix,new]))
                if city == "singapore":
                    j, = np.flatnonzero(ids == 60)
                    cases.append([seed,name,arm,old[j],new[j],delta[j]])
        print(city, seed, "checked", flush=True)
    for name, pred in models.items():
        err = np.linalg.norm(pred[:,:,:2]-log[:,:,:2], axis=-1)
        for j, h in enumerate(H):
            tp, fp, fn, unk = counts[name][:,j]
            row = reference[j]
            if name == "cv":
                np.testing.assert_array_equal([tp,fp,fn,unk],
                    [int(row[k]) for k in ("tp","fp","fn","unknown_hits")])
                np.testing.assert_allclose(np.nanmean(err[:,j]), float(row["mean_m"]))
            if tp+fn != int(row["tp"])+int(row["fn"]):
                raise ValueError("Changed reference population")
            horizons.append([city,name,h,len(idx),int((gate == name).sum()),np.isnan(err[:,j]).sum(),
                             np.nanmean(err[:,j]),np.nanpercentile(err[:,j],90),tp,fp,fn,unk,
                             fp/(tp+fp) if tp+fp else "",fn/(tp+fn) if tp+fn else ""])
    for (name, arm), entries in metrics.items():
        changed, delta, error = [np.stack(x) for x in zip(*entries)]
        for key, rows in [*zip(SEEDS, entries), ("pooled",(changed,delta,error))]:
            ch, diff, value = rows
            diff_clip = diff.mean(0) if diff.ndim == 2 else diff
            ci = interval(np.bincount(group,diff_clip),np.bincount(group),w)
            scores.append([city,name,arm,key,ch.size,ch.sum(),(diff<0).sum(),(diff>0).sum(),
                           value.mean(),*ci])


def main():
    r.torch.set_num_threads(2)
    horizons, scores, cases = [], [], []
    for city in CITIES:
        run(city, horizons, scores, cases)
    write("v38e_motion.csv","city model seconds actors hybrid_uses missing mean_m p90_m tp fp fn unknown_hits false_share miss_share",horizons)
    write("v38e_scores.csv","city model arm seed decisions changed better worse ade delta_ade lo hi",scores)
    write("v38e_case60.csv","seed model arm cv_choice choice delta_ade",cases)


if __name__ == "__main__":
    main()
