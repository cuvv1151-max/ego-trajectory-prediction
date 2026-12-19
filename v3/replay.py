"""Six-second H2 development runs. Smoke checks never enter the full results."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from experiments.round7_mpc import METRICS
from experiments.round8_mpc import CONFIG
from experiments.v2_data import DEVELOPMENT, check_map, load, read_routes, signals
from experiments.v2_dev_replay import index_for
from experiments.v2_p2_dev import r0_planner
from src.datasets.scene_context import Lights
from src.evaluation.replay import stats
from src.models import mpc, mpc_hold
from src.simulation.runner_v2 import FRAMES, REPLAN, TICKS, V1Policy, run_v2
from src.simulation.v2_lazy import LazyHybrid
from v3.checkpoint import checkpoint, key_for
from v3.prepare import digest
from v3.evaluate import JOBS, OUT, audit, read_model, require


def replay(name, path, smoke):
    require(name in DEVELOPMENT, "Unexpected city")
    torch.set_num_threads(2)
    rows, key = audit()
    check_map(path, name)
    d = load(name)
    layers, index = index_for(path, name)
    rings = list(layers[1].values()) + layers[2]
    area = mpc.Drivable(rings)
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    if smoke:
        n = 4
        offsets = d["offsets"][:n*FRAMES+1]
        d = dict(poses=d["poses"][:n], times=d["times"][:n], T=d["T"][:n],
                 parent=d["parent"][:n], boxes=d["boxes"][:offsets[-1]], offsets=offsets)
        routes = routes[:n]
    folder = OUT/"replays"
    folder.mkdir(exist_ok=True)
    source = key_for(key, digest(path), str(CONFIG), torch.__version__, np.__version__,
                     d["T"], d["poses"], d["times"], d["offsets"], d["boxes"],
                     *[digest(p) for base in ("src","experiments","v3")
                       for p in sorted(Path(base).rglob("*.py"))])
    with ZipFile(OUT/"v32_results.zip") as archive:
        for (mode, seed), info in zip(JOBS, rows):
            if smoke and seed != 17:
                continue
            out = folder/f"{name}_{mode}_{seed}.npz"
            if not smoke and out.exists():
                with np.load(out) as z:
                    for field in ("T","parent"):
                        np.testing.assert_array_equal(z[field],d[field])
                    require(str(z["weights"]) == info["weights"] and str(z["inputs"]) == key,
                            "Cache mismatch")
                    require(all(z[k].shape == d["T"].shape and np.isfinite(z[k]).all()
                                for k in METRICS), "Invalid cache")
                print("Verified existing", out.name, flush=True)
                continue
            print("Starting", name, mode, seed, len(d["T"]), "clips", flush=True)
            model, _ = read_model(archive, mode, seed, key)
            planner = LazyHybrid(V1Policy(r0_planner(seed,path,d)), model,index,lights,routes,seed=seed)
            executor = mpc_hold.make("H2",area,mpc_hold.Traffic(d["boxes"],d["offsets"],d["times"]),CONFIG)
            if not smoke:
                cache = OUT/"steps"/out.stem
                executor = checkpoint(planner, executor, cache, key_for(source,info["weights"]))
            start = perf_counter()
            def progress(state, context, plan, tick):
                print(name, mode, seed, "planning step", tick//REPLAN+1, "of",
                      len(range(0,TICKS,REPLAN)), round(perf_counter()-start,1), "s", flush=True)
                return plan
            trace = run_v2(planner,executor,d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],
                           on_plan=progress)
            seconds = perf_counter()-start
            values = stats(trace,d,rings)
            if not smoke:
                with TemporaryDirectory(dir=folder) as tmp:
                    stage = Path(tmp)/out.name
                    np.savez(stage, T=d["T"], parent=d["parent"], weights=info["weights"], inputs=key,
                             seconds=seconds, **{k:values[k] for k in METRICS})
                    if sys.platform == "win32":
                        # Windows rename refuses existing targets and needs no hard links.
                        stage.rename(out)
                    else:
                        out.hardlink_to(stage)
                for prefix in ("draw", "control"):
                    for tick in range(TICKS):
                        (cache/f"{prefix}{tick}.npz").unlink(missing_ok=True)
            else:
                require(planner.seconds_model > 0, "No diffusion call in probe")
            print(name, mode, seed, len(trace), "clips", round(seconds,2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("city", choices=DEVELOPMENT)
    parser.add_argument("map",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    replay(args.city,args.map,args.smoke)
