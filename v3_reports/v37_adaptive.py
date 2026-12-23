"""V3.7 adaptive penalties on frozen development replays."""
import argparse
from pathlib import Path

import numpy as np

from tools.round9_batch import bind, exclusive
from v3_reports import v36_ablation as prev
from v3_reports.v34_full import CITIES, ROOT, SEEDS, r
from v3_reports.v34_rank import penalties, rerank

full = prev.full
OUT = r.OUT / "v37"
ARMS = ("D1", "D2", "D3")


def scales(state, traffic, arm):
    """One pair of multipliers per active clip. Velocities in world m/s."""
    if arm not in ARMS:
        raise ValueError(arm)
    speed = np.maximum(0., state[:, 3])
    road = np.ones(len(state))
    risk = np.zeros(len(state))
    if arm in ("D1", "D3"):
        road += .5 * np.clip(speed / 10., 0., 1.)
    ep, box, vel = traffic
    if arm in ("D2", "D3") and len(ep):
        heading = np.column_stack((np.cos(state[:, 2]), np.sin(state[:, 2])))
        center = state[:, :2] + r.mpc.CENTER * heading
        delta = box[:, :2] - center[ep]
        dist = np.linalg.norm(delta, axis=1)
        relative = vel - (speed[:, None] * heading)[ep]
        closing = -(relative * delta).sum(1) / np.maximum(dist, 1e-6)
        # Ignore separating and parallel actors. Bounded radial closure over 3 s.
        proximity = np.clip(1. - dist / 30., 0., 1.)
        urgency = np.clip(3. * closing / np.maximum(dist, 1.), 0., 1.)
        np.maximum.at(risk, ep, proximity * urgency)
    return road[:, None], 1. + .5 * risk[:, None]


def adaptive_cost(draws, state, area, traffic, arm):
    road, vehicles = scales(state, traffic, arm)
    fixed = penalties(draws, state[:, :3], area, traffic, "M2")
    map_cost = penalties(draws, state[:, :3], area, traffic, "M1")
    return fixed + (road - 1.) * map_cost + (vehicles - 1.) * (fixed - map_cost)


def score(draws, area, arm, changes, timestamps):
    # Keep V3.4 medoid, tie-breaking, active row ordering and history cutoff.
    def observe(state, ctx, local, tick):
        def cost(batch, pose, area, traffic, arm):
            active = np.isfinite(draws[:, tick // 5, 0, 0, 0])
            current = state[active]
            np.testing.assert_array_equal(current[:, :3], pose)
            return adaptive_cost(batch, current, area, traffic, arm)

        callback = bind(rerank, penalties=cost)(draws, area, arm, changes, timestamps)
        return callback(state, ctx, local, tick)
    return observe


def source_key():
    return r.key_for(prev.source_key(), r.digest(Path(__file__)))


verify = bind(prev.verify, OUT=OUT, source_key=source_key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    run = bind(full.run, OUT=OUT, ARMS=ARMS, source_key=source_key, rerank=score)
    with exclusive(OUT / "run.lock"):
        r.require(len(full.status()) == 18, "Incomplete original runs")
        _, key = r.audit()
        for city, path in zip(CITIES, args.maps):
            verify(city, path, key, ())
        with r.ZipFile(r.OUT / "v32_results.zip") as archive:
            for city, path in zip(CITIES, args.maps):
                run(city, path, archive, key)
                verify(city, path, key, ARMS)
        print("Verified all 18 V3.7 runs", flush=True)


if __name__ == "__main__":
    main()
