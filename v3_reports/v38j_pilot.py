"""Paired nonreactive CPU/CUDA pilot. No official cache reads or writes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.history55 import lengths_of, History5
from experiments.round65_calibrate import Mix, Calibrated, Expert
from src.datasets.scene_context import MapIndex
from v3.temporal import TemporalDiffusion
from v3_reports.v34_trace import record
from v3_reports.v38i_full import ARMS, h, r, scorer

FLAGS = ("off_map", "overlap", "reaches_2m")
METRICS = FLAGS + ("mean_error", "final_error")


def unpack_geometry(xy, sizes, counts):
    if (sizes <= 0).any() or (counts <= 0).any() or sizes.sum()!=len(xy) or counts.sum()!=len(sizes):
        raise ValueError("Invalid geometry")
    rings = np.split(xy, sizes.cumsum()[:-1])
    parts = []
    offset = 0
    for count in counts:
        parts.append(rings[offset] if count == 1 else tuple(rings[offset:offset+count]))
        offset += count
    return parts


def load():
    manifest = Path("manifest.json").read_bytes()
    for name, digest in json.loads(manifest).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Bundle mismatch " + name)
    with np.load("pilot.npz") as z:
        data = dict(z)
    with np.load("geometry.npz") as z:
        parts = unpack_geometry(**z)
    meta = json.loads(Path("map.json").read_bytes())
    end = len(meta["lines"])
    lines = dict(zip(meta["lines"], parts[:end], strict=True))
    stop = end + len(meta["areas"])
    areas = dict(zip(meta["areas"], parts[end:stop], strict=True))
    graph = {int(k):v for k,v in meta["graph"].items()}
    index = MapIndex.build(lines, {int(k):v for k,v in meta["groups"].items()})
    lights = r.Lights([],[],[],[])
    lights.states = {(j,t,c):s for j,t,c,s in meta["lights"]}
    weights = torch.load("weights.pt", map_location="cpu", weights_only=True)

    def restore(net, name):
        net.load_state_dict(weights[name])
        return net.eval()

    v = Mix.__new__(Mix)
    v.layers = lines, areas, parts[stop:], graph
    v.lengths = lengths_of(lines)
    v.name, v.variant, v.router = "lead", "switch", None
    v.gate = {k:x for k,x in data.items() if k.startswith("lead")}
    base = restore(History5("transformer","quadratic"), "quadratic")
    v.models = [Calibrated(base, data["a"], data["c"]), restore(History5("transformer","linear"),"linear")]
    v.hard, v.weighted = restore(Expert(),"hard"), restore(Expert(),"weighted")
    model = restore(TemporalDiffusion("attention"), "attention")
    maps = h.Maps(parts[end:])
    print("bundle", hashlib.sha256(manifest).hexdigest(), flush=True)
    return data, v, model, index, lights, list(map(tuple,meta["routes"])), maps


def run(inputs, device, arm):
    d, v, model, index, lights, routes, maps = inputs
    v.weights, v.active, v.world = [], [], []
    planner = r.LazyHybrid(r.V1Policy(v), model.to(device), index, lights, routes, seed=17)
    executor = r.mpc_hold.make("H2", maps.base, r.mpc_hold.Traffic(
        d["boxes"], d["offsets"], d["times"]), r.CONFIG)
    draws, _, _ = record(planner, d["ids"])
    choices = np.full((len(routes),12), -1, int)
    score = scorer(maps)(draws, maps.base, arm, np.zeros_like(choices, bool), d["times"])
    elapsed = [0., 0.]

    def observe(state, ctx, plan, tick):
        t = perf_counter()
        result = score(state, ctx, plan, tick)
        elapsed[0] += perf_counter()-t
        j = tick//5
        batch = draws[:,j]
        active = np.isfinite(batch[:,0,0,0])
        match = (batch[active] == result[active,None]).all((2,3))
        if not match.any(1).all():
            raise ValueError("Unmatched candidate")
        choices[active,j] = match.argmax(1)
        return result

    def control(*args):
        t = perf_counter()
        result = executor(*args)
        elapsed[1] += perf_counter()-t
        return result

    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    trace = r.run_v2(planner, control, d["poses"][:,:5], d["times"][:,:5],
                     d["boxes"], d["offsets"], on_plan=observe)
    if device == "cuda":
        torch.cuda.synchronize()
    timing = dict(total_s=perf_counter()-start, model_medoid_s=planner.seconds_model,
                  tokens_s=planner.seconds_tokens, low_speed_s=planner.seconds_v1,
                  score_s=elapsed[0], h2_s=elapsed[1])
    if trace.shape != (len(routes),61,6) or not np.isfinite(trace).all():
        raise ValueError("Invalid rollout")
    return trace, choices, r.stats(trace,d,maps.rings), timing


def compare(a,b):
    delta = np.linalg.norm(a[0][:,:,:2]-b[0][:,:,:2], axis=2)
    return dict(max_position_m=float(delta.max()), mean_position_m=float(delta.mean()),
                changed_choices=int((a[1]!=b[1]).sum()),
                changed_fallbacks=int(((a[1]<0)!=(b[1]<0)).sum()),
                **{k+"_flips":int((a[2][k]!=b[2][k]).sum()) for k in FLAGS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if args.repeats < 1 or (not args.cpu_only and not torch.cuda.is_available()):
        parser.error("Positive repeats and CUDA required unless using --cpu-only")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(torch.__version__, np.__version__, "CPU" if args.cpu_only else torch.cuda.get_device_name(0))
    inputs = load()
    d = inputs[0]
    for arm in args.arms:
        devices = ["cpu"] if args.cpu_only else ["cpu","cuda"]
        times = {device:[] for device in devices}
        for rep in range(-1,args.repeats):
            pair = {}
            for device in devices if rep%2==0 else devices[::-1]:
                result = run(inputs, device, arm)
                pair[device] = result
                if rep >= 0:
                    times[device].append(result[3]["total_s"])
                print(arm, device, rep, json.dumps(result[3]), flush=True)
            cpu = pair["cpu"]
            ref = {k:float(np.max(np.abs(cpu[2][k].astype(float)-d[arm+k]))) for k in METRICS}
            print("CPU vs V3.8i max", json.dumps(ref), flush=True)
            if "cuda" in pair:
                print("paired", json.dumps(compare(cpu,pair["cuda"])), flush=True)
        med = {k:median(v) for k,v in times.items()}
        if "cuda" in med:
            med["speedup"] = med["cpu"]/med["cuda"]
        print(arm, "median seconds", json.dumps(med), flush=True)


if __name__ == "__main__":
    main()
