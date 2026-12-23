"""Development-only scoring pilot. Each variant replans on its own state."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.models.bicycle import world_plan
from src.simulation.v2_lazy import Rows
from v3.status import KEYS, RUNS
from v3_reports.v34_trace import CITIES, ROOT, OUT, r, record, subset

ARMS = ("baseline", "M1", "M2", "M3")
SEEDS = (17, 37, 73)


def penalties(draws, pose, area, traffic, arm):
    n, k = draws.shape[:2]
    xy = world_plan(np.repeat(pose, k, axis=0), draws.reshape(-1, 6, 2)).reshape(n, k, 6, 2)
    cost = 4.0 * area.outside(xy).mean(-1)
    if arm == "M1":
        return cost
    delta = np.diff(xy, axis=2, prepend=np.broadcast_to(pose[:, None, None, :2], (n,k,1,2)))
    yaw = np.where(np.linalg.norm(delta, axis=-1) > .05,
                   np.arctan2(delta[..., 1], delta[..., 0]), pose[:, None, None, 2])
    ego = np.concatenate([xy, yaw[..., None]], axis=-1)
    ep, box, vel = traffic
    risk = np.zeros((n,k,6), bool)
    for start in range(0, len(ep), 512):
        sl = slice(start, start+512)
        actors = np.repeat(box[sl, None, :].astype(float), 6, axis=1)
        actors[:, :, :2] += vel[sl, None, :] * (.5*np.arange(1,7))[None, :, None]
        hit = r.mpc.overlaps(ego[ep[sl]], actors[:, None], r.mpc.LENGTH, r.mpc.WIDTH)
        np.logical_or.at(risk, ep[sl], hit)
    cost += 6.0*risk.mean(-1)
    if arm == "M3":
        accel = np.linalg.norm(np.diff(delta, axis=2)*4, axis=-1).mean(-1)
        distance = np.linalg.norm(draws[:, :, -1], axis=-1)
        shortfall = np.maximum(0, np.median(distance, axis=1, keepdims=True)-distance)
        cost += .05*accel + .10*shortfall
    return cost


def observed_traffic(ctx, timestamps):
    # Keep frame numbers aligned with the runner's 65-frame offsets.
    past = timestamps[:, :ctx.current+1]
    return r.mpc.Traffic(ctx.boxes, ctx.offsets, past).at(ctx.tick)


def rerank(draws, area, arm, changes, timestamps):
    def observe(state, ctx, local, tick):
        j = tick//5
        ids = np.flatnonzero(np.isfinite(draws[:, j, 0, 0, 0]))
        if not len(ids):
            return local
        ep, box, vel = observed_traffic(ctx, timestamps)
        lookup = np.full(len(state), -1)
        lookup[ids] = np.arange(len(ids))
        keep = lookup[ep] >= 0
        batch = draws[ids, j]
        cost = penalties(batch, state[ids, :3], area,
                         (lookup[ep[keep]], box[keep], vel[keep]), arm)
        p = r.torch.from_numpy(batch)
        gaps = r.torch.linalg.norm(p[:, :, None]-p[:, None], dim=-1).mean(-1).mean(2).numpy()
        ix = np.arange(len(ids))
        np.testing.assert_array_equal(batch[ix, gaps.argmin(1)], local[ids])
        chosen = batch[ix, (gaps+cost).argmin(1)]
        changes[ids, j] = (chosen != local[ids]).any((1,2))
        local[ids] = chosen
        return local
    return observe


def evaluate(city, path, ids, archive, key):
    r.check_map(path, city)
    data = r.load(city)
    layers, index = r.index_for(path, city)
    rings = list(layers[1].values()) + layers[2]
    area = r.mpc.Drivable(rings)
    lights = Rows(r.Lights.load(r.signals(city), data), ids)
    routes = r.read_routes(city, data)
    d = subset(data, ids)
    for seed in SEEDS:
        name = f"{city}_attention_{seed}.npz"
        model, _ = r.read_model(archive, "attention", seed, key)
        for arm in ARMS:
            changes = np.zeros((len(ids), 12), bool)
            if arm == "baseline":
                with np.load(OUT/name) as z:
                    np.testing.assert_array_equal(z["ids"], ids)
                    trace = z["trace"]
            else:
                planner = r.LazyHybrid(r.V1Policy(r.r0_planner(seed, path, data)), model, index,
                                       lights, [routes[i] for i in ids], seed=seed)
                executor = r.mpc_hold.make("H2", area, r.mpc_hold.Traffic(
                    d["boxes"], d["offsets"], d["times"]), r.CONFIG)
                draws, _, _ = record(planner, ids)
                trace = r.run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5],
                                 d["boxes"], d["offsets"],
                                 on_plan=rerank(draws, area, arm, changes, d["times"]))
            values = r.stats(trace, d, rings)
            if arm == "baseline":
                with np.load(RUNS/name) as z:
                    for k in ("off_map", "overlap"):
                        np.testing.assert_array_equal(values[k], z[k][ids])
            print(city, seed, arm, "exits", int(values["off_map"].sum()), flush=True)
            for i, idx in enumerate(ids):
                yield dict(city=city, seed=seed, arm=arm, clip=idx, switches=changes[i].sum(),
                           **{k:float(values[k][i]) for k in KEYS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    _, key = r.audit()
    with (ROOT/"results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    rows = []
    with r.ZipFile(r.OUT/"v32_results.zip") as archive:
        for city, path in zip(CITIES, args.maps):
            ids = np.array(sorted({int(c["clip_index"]) for c in cases if c["city"] == city}))
            rows.extend(evaluate(city, path, ids, archive, key))
    with (ROOT/"results/v34c_scores.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
