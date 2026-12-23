"""D3 with history-only traffic forecasts. Single retrospective clip, all replans."""
import argparse
import csv
from pathlib import Path

import numpy as np

from v3_reports.v38_models import forecasts, tracks, select, compare, write
from v3_reports.v38_trace60 import (CITY, CLIP, SEEDS, ROOT, ARMS, Rows, subset, record,
                                    scales, penalties, verify, r)


def replay(seed, name, planner, executor, d, rings, area):
    draws, _, _ = record(planner, np.array([CLIP]))
    decisions = []

    def observe(state, ctx, plan, tick):
        batch = draws[:, tick//5]
        if not np.isfinite(batch).all():
            r.require(np.isnan(batch).all() and np.float32(state[0,3]) < planner.slow, "Fallback")
            decisions.append(-1)
            return plan
        past = d["times"][:, :ctx.current+1]
        ep, box, vel, speed, acc, _ = r.mpc_hold.Traffic(ctx.boxes, ctx.offsets, past).motion(tick)
        times = past[:, ctx.frames]
        models, _ = forecasts(tracks(ctx, ep), (times-times[:, -1:])[ep], box, vel, speed, acc)
        traffic = ep, box, vel
        road, cars = scales(state, traffic, "D3")
        a = penalties(batch, state[:, :3], area, traffic, "M1")
        # Passing the forecast twice keeps the evaluation helper free of future labels.
        risk, _ = compare(state[:, :3], batch, ep, models[name], models[name])
        b = (a + 6*risk[0].mean(2))-a
        pick = int(select(batch,a,b,road,cars)["d3"][0])
        decisions.append(pick)
        return batch[:,pick].copy()

    trace = r.run_v2(planner,executor,d["poses"][:,:5],d["times"][:,:5],
                     d["boxes"],d["offsets"],on_plan=observe)
    r.require(len(decisions) == 12, "Incomplete replay")
    return decisions, r.stats(trace,d,rings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map", type=Path)
    path = parser.parse_args().map
    r.torch.set_num_threads(2)
    _, key = r.audit()
    verify(CITY,path,key,ARMS)
    data = r.load(CITY)
    ids = np.array([CLIP])
    d = subset(data,ids)
    layers,index = r.index_for(path,CITY)
    rings = list(layers[1].values())+layers[2]
    area = r.mpc.Drivable(rings)
    lights = Rows(r.Lights.load(r.signals(CITY),data),ids)
    routes = [r.read_routes(CITY,data)[CLIP]]
    with (ROOT/"results/v38e_case60.csv").open() as f:
        expected = {(int(x["seed"]),x["model"]): int(x["choice"])
                    for x in csv.DictReader(f) if x["arm"] == "d3"}
    with (ROOT/"results/v38c_summary.csv").open() as f:
        ref = {int(x["seed"]): x for x in csv.DictReader(f) if x["arm"] == "D3"}
    rows = []
    fields = "mean_error final_error distance overlap off_map"
    with r.ZipFile(r.OUT/"v32_results.zip") as archive:
        for seed in SEEDS:
            model,_ = r.read_model(archive,"attention",seed,key)
            for name in ("cv","ca","ctrv","regression","hybrid"):
                planner = r.LazyHybrid(r.V1Policy(r.r0_planner(seed,path,data)),model,index,lights,routes,seed=seed)
                executor = r.mpc_hold.make("H2",area,r.mpc_hold.Traffic(
                    d["boxes"],d["offsets"],d["times"]),r.CONFIG)
                picks, m = replay(seed,name,planner,executor,d,rings,area)
                r.require(picks[0] == expected[seed,name], "First pick drift")
                values = [m[k][0] for k in fields.split()]
                if name == "cv":
                    np.testing.assert_allclose(values,[float(ref[seed][k]) for k in fields.split()],
                                               atol=.001,rtol=0)
                rows.append([seed,name,*values,*picks])
                print(seed,name,values[0],flush=True)
    write("v38e_replay60.csv","seed model "+fields+" "+" ".join(f"p{i}" for i in range(12)),rows)


if __name__ == "__main__":
    main()
