"""V3.8a. Recreate the first Attention decision with the original clip keys."""
import argparse
from pathlib import Path

import numpy as np

from src.simulation.runner_v2 import Context, visible
from src.simulation.v2_lazy import K, M, Rows, map_tokens, scene_tokens, subset
from src.models.v2_diffusion import sample_rows
from tools.round9_batch import exclusive
from v3_reports.v37_adaptive import CITIES, SEEDS, r, verify, ARMS, source_key
from v3_reports.v34_rank import observed_traffic, penalties
from v3_reports.v37_adaptive import scales

OUT = r.OUT / "v38a"


def initial(d):
    h, t = d["poses"][:, :5], d["times"][:, :5]
    v = np.linalg.norm(h[:, 4, :2] - h[:, 3, :2], axis=1) / (-t[:, 3])
    state = np.column_stack([h[:, 4], v, np.zeros((len(v), 2))])
    boxes, offsets = visible(d["boxes"], d["offsets"], 4)
    return Context(0, state, h, t, tuple(range(5)), boxes, offsets)


def generate(city, path, key, archive):
    verify(city, path, key, ARMS)
    d = r.load(city)
    layers, index = r.index_for(path, city)
    area = r.mpc.Drivable(list(layers[1].values()) + layers[2])
    ctx = initial(d)
    ids = np.flatnonzero(ctx.state[:, 3].astype(np.float32) >= 2/3)
    sub = subset(ctx, ids)
    scene = scene_tokens(sub, K)
    lights = Rows(r.Lights.load(r.signals(city), d), ids)
    routes = r.read_routes(city, d)
    lanes = map_tokens(sub, index, lights, [routes[i] for i in ids], M)
    features = dict(ego=scene.ego, times=scene.times, speed=scene.speed, agents=scene.agents,
                    agent_mask=scene.mask, segments=lanes.segments.astype(np.int32),
                    lane_flags=lanes.attributes.astype(np.uint8), pose=sub.history[:, -1],
                    target=np.zeros((len(ids), 6, 2), np.float32))
    traffic = observed_traffic(sub, sub.times)
    road, cars = scales(sub.state, traffic, "D3")
    print(city, len(ids), "active of", len(ctx.state), flush=True)
    for seed in SEEDS:
        model, meta = r.read_model(archive, "attention", seed, key)
        target = OUT / f"{city}_{seed}.npz"
        sig = r.key_for(source_key(), r.digest(Path(__file__)), key, meta["weights"],
                        city, seed, ids, d["T"], *features.values(), *traffic, r.digest(path))
        if target.exists():
            with np.load(target) as z:
                r.require(str(z["signature"]) == sig, "Stale first-step cache")
                for k in ("draws", "map_cost", "traffic_cost", "road", "cars"):
                    r.require(np.isfinite(z[k]).all(), "Invalid cache")
            print("Reused", target.name, flush=True)
            continue
        draws = sample_rows(model, features, index, True, [(seed, int(i), 0) for i in ids], 16, 512)
        a = penalties(draws, sub.state[:, :3], area, traffic, "M1")
        b = penalties(draws, sub.state[:, :3], area, traffic, "M2") - a
        r.require(np.isfinite(draws).all() and (b >= 0).all(), "Invalid candidate")
        tmp = target.with_suffix(".tmp.npz")
        np.savez(tmp, signature=sig, ids=ids, T=d["T"], draws=draws, map_cost=a,
                 traffic_cost=b, road=road, cars=cars)
        tmp.replace(target)
        print("Saved", target.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with exclusive(OUT / "run.lock"):
        _, key = r.audit()
        with r.ZipFile(r.OUT / "v32_results.zip") as archive:
            for city, path in zip(CITIES, args.maps):
                generate(city, path, key, archive)


if __name__ == "__main__":
    main()
