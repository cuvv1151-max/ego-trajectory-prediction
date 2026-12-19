"""V3.4d full development replay. Resume only under identical inputs."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.round9_batch import exclusive
from v3.status import status, inspect_run
from v3_reports.v34_rank import r, record, rerank, SEEDS, KEYS, RUNS, CITIES, ROOT

OUT = r.OUT / "v34d"
ARMS = ("M2", "M3")


def source_key():
    paths = [p for folder in ("src", "experiments", "v3") for p in sorted((ROOT/folder).rglob("*.py"))]
    paths.extend(ROOT/"v3_reports"/f"v34_{mod}.py" for mod in ("trace", "rank", "full"))
    return r.key_for(r.torch.__version__, np.__version__, str(r.CONFIG), *map(r.digest, paths))


def run(city, path, archive, key):
    r.check_map(path, city)
    d = r.load(city)
    layers, index = r.index_for(path, city)
    rings = list(layers[1].values()) + layers[2]
    area = r.mpc.Drivable(rings)
    lights = r.Lights.load(r.signals(city), d)
    routes = r.read_routes(city, d)
    ids = np.arange(len(d["T"]))
    source = source_key()
    data_key = r.key_for(source, city, key, r.digest(path), r.digest(r.signals(city)),
                         r.digest(ROOT/f"artifacts/v2/routes_{city}.npz"),
                         *[d[k] for k in ("T","parent","poses","times","offsets","boxes")])
    for seed in SEEDS:
        with np.load(RUNS/f"{city}_attention_{seed}.npz") as z:
            weight = str(z["weights"])
            np.testing.assert_array_equal(z["T"], d["T"])
            np.testing.assert_array_equal(z["parent"], d["parent"])
            r.require(str(z["inputs"]) == key, "Baseline input mismatch")
        model, _ = r.read_model(archive, "attention", seed, key)
        for arm in ARMS:
            name = f"{city}_{arm}_{seed}"
            target = OUT/f"{name}.npz"
            sig = r.key_for(data_key, weight, name)
            if target.exists():
                inspect_run(target, d["T"], d["parent"], weight, key)
                with np.load(target) as z:
                    r.require(str(z["signature"]) == sig, "Run input drift")
                print("Verified existing", name, flush=True)
                continue
            print("Starting", name, len(ids), flush=True)
            planner = r.LazyHybrid(r.V1Policy(r.r0_planner(seed, path, d)), model, index, lights, routes, seed=seed)
            executor = r.mpc_hold.make("H2", area, r.mpc_hold.Traffic(
                d["boxes"], d["offsets"], d["times"]), r.CONFIG)
            cache = OUT/"steps"/name
            execute = r.checkpoint(planner, executor, cache, sig)
            draws, _, _ = record(planner, ids)
            changes = np.zeros((len(ids), 12), bool)
            score = rerank(draws, area, arm, changes, d["times"])
            timing = []
            start = perf_counter()

            def observe(state, ctx, local, tick):
                t = perf_counter()
                output = score(state, ctx, local, tick)
                timing.append(1000*(perf_counter()-t))
                print(name, "plan", tick//5+1, "/12", round(perf_counter()-start,1), "s", flush=True)
                return output

            trace = r.run_v2(planner, execute, d["poses"][:, :5], d["times"][:, :5],
                             d["boxes"], d["offsets"], on_plan=observe)
            values = r.stats(trace, d, rings)
            tmp = target.with_suffix(".partial.npz")
            np.savez(tmp, T=d["T"], parent=d["parent"], weights=weight, inputs=key,
                     signature=sig, source=source, score_ms=timing, switches=changes.sum(1),
                     **{k:values[k] for k in KEYS})
            inspect_run(tmp, d["T"], d["parent"], weight, key)
            tmp.replace(target)
            print("Verified", name, flush=True)
            for prefix in ("draw", "control"):
                for tick in range(60):
                    (cache/f"{prefix}{tick}.npz").unlink(missing_ok=True)
            del draws, score, observe, execute, planner, executor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with exclusive(OUT/"run.lock"):
        r.require(len(status())==18, "Incomplete original development results")
        _, key = r.audit()
        with r.ZipFile(r.OUT/"v32_results.zip") as archive:
            for city, path in zip(CITIES, args.maps):
                run(city, path, archive, key)
        print("All 12 runs verified", flush=True)


if __name__ == "__main__":
    main()
