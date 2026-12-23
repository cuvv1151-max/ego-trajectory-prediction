"""V3.4b. Matched development replay with original clip keys and plan capture."""
import argparse
import csv
from pathlib import Path
from types import FunctionType, MethodType

import numpy as np

from src.evaluation.replay import align, off_map

from src.simulation.v2_lazy import Rows
from v3 import replay as r
from v3.status import CITIES, ROOT, RUNS, status

OUT = r.OUT / "v34_traces"


def subset(data, ids):
    offsets = data["offsets"]
    counts = np.diff(offsets).reshape(-1, r.FRAMES)[ids]
    boxes = [data["boxes"][offsets[i*r.FRAMES]:offsets[(i+1)*r.FRAMES]] for i in ids]
    return dict(poses=data["poses"][ids], times=data["times"][ids],
                boxes=np.concatenate(boxes), offsets=np.r_[0, counts.ravel().cumsum()])


def record(planner, ids):
    draws = np.full((len(ids), 12, 16, 6, 2), np.nan, dtype=np.float32)
    chosen = np.full((len(ids), 12, 6, 2), np.nan)
    original = planner.plan.__func__
    sample = original.__globals__["sample_rows"]

    def capture(model, samples, table, route, keys, count, chunk):
        mapped = [(seed, int(ids[row]), tick) for seed, row, tick in keys]
        values = sample(model, samples, table, route, mapped, count, chunk)
        for (_, row, tick), value in zip(keys, values):
            draws[row, tick//r.REPLAN] = value
        return values

    fn = FunctionType(original.__code__, dict(original.__globals__, sample_rows=capture))
    planner.plan = MethodType(fn, planner)

    def observe(state, context, local, tick):
        chosen[:, tick//r.REPLAN] = local
        return local

    return draws, chosen, observe


def run(city, path, ids, archive, key):
    r.check_map(path, city)
    data = r.load(city)
    layers, index = r.index_for(path, city)
    rings = list(layers[1].values()) + layers[2]
    area = r.mpc.Drivable(rings)
    lights = Rows(r.Lights.load(r.signals(city), data), ids)
    routes = r.read_routes(city, data)
    d = subset(data, ids)
    for mode, seed in r.JOBS:
        if mode == "mean":
            continue
        name = f"{city}_{mode}_{seed}.npz"
        model, _ = r.read_model(archive, mode, seed, key)
        planner = r.LazyHybrid(r.V1Policy(r.r0_planner(seed, path, data)), model, index,
                               lights, [routes[i] for i in ids], seed=seed)
        executor = r.mpc_hold.make("H2", area, r.mpc_hold.Traffic(
            d["boxes"], d["offsets"], d["times"]), r.CONFIG)
        draws, chosen, observe = record(planner, ids)
        trace = r.run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5],
                         d["boxes"], d["offsets"], on_plan=observe)
        values = r.stats(trace, d, rings)
        poses = align(trace, d["times"][:, 4:])
        outside = off_map(poses, rings)
        active = trace[:, :-1:5, 3].astype(np.float32) >= planner.slow
        np.testing.assert_array_equal(np.isfinite(draws).all((2, 3, 4)), active)
        matches = (draws == chosen[:, :, None]).all((-2, -1))
        np.testing.assert_array_equal(matches.any(2), active)
        selected = np.where(active, matches.argmax(2), -1)
        with np.load(RUNS/name) as old:
            np.testing.assert_array_equal(old["T"][ids], data["T"][ids])
            ref = {k: old[k][ids] for k in ("mean_error", "off_map", "overlap")}
        print(name, "off mismatches", (values["off_map"] != ref["off_map"]).sum(),
              "max error drift", abs(values["mean_error"]-ref["mean_error"]).max(), flush=True)
        np.savez_compressed(OUT/name, ids=ids, draws=draws, chosen=chosen, trace=trace,
                            times=d["times"][:, 4:], outside=outside, selected=selected,
                            error=values["mean_error"], replay_overlap=values["overlap"], **ref)
    return rings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    if len(status()) != 18:
        raise SystemExit("Incomplete development set")
    _, key = r.audit()
    OUT.mkdir(exist_ok=True)
    with (ROOT/"results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    with r.ZipFile(r.OUT/"v32_results.zip") as archive:
        for city, path in zip(CITIES, args.maps):
            ids = np.array(sorted({int(c["clip_index"]) for c in cases if c["city"] == city}))
            run(city, path, ids, archive, key)


if __name__ == "__main__":
    main()
