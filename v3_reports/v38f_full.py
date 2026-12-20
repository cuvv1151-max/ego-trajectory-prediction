"""V3.8f. Full development replays with history-only D3 traffic forecasts."""
import argparse
from pathlib import Path

import numpy as np

from tools.round9_batch import bind, exclusive
from v3_reports import v37_adaptive as cv
from v3_reports.v37_adaptive import CITIES, ROOT, full, penalties, r, scales
from v3_reports.v38_models import compare, forecasts, select, tracks

OUT = r.OUT / "v38f"
ARMS = ("ca", "ctrv", "hybrid")


def score(draws, area, arm, changes, timestamps):
    if arm not in ARMS:
        raise ValueError(arm)

    def observe(state, ctx, local, tick):
        j = tick // 5
        batch = draws[:, j]
        active = np.isfinite(batch[:, 0, 0, 0])
        ids = np.flatnonzero(active)
        if not len(ids):
            return local
        past = timestamps[:, :ctx.current+1]
        ep, box, vel, speed, acc, _ = r.mpc_hold.Traffic(ctx.boxes, ctx.offsets, past).motion(tick)
        keep = active[ep]
        history = tracks(ctx, ep)[keep]
        times = past[:, ctx.frames]
        rel = (times-times[:, -1:])[ep[keep]]
        box, vel = box[keep], vel[keep]
        pred = forecasts(history, rel, box, vel, speed[keep], acc[keep])[0][arm]
        ix = np.searchsorted(ids, ep[keep])
        traffic = ix, box, vel
        road, cars = scales(state[ids], traffic, "D3")
        pose = state[ids, :3]
        plans = batch[ids]
        a = penalties(plans, pose, area, traffic, "M1")
        # Both slots contain predictions. There is no logged future in scoring.
        risk, _ = compare(pose, plans, ix, pred, pred)
        b = (a+6*risk[0].mean(2))-a
        pick = select(plans, a, b, road, cars)
        rows = np.arange(len(ids))
        np.testing.assert_array_equal(plans[rows, pick["medoid"]], local[ids])
        chosen = plans[rows, pick["d3"]]
        changes[ids, j] = (chosen != local[ids]).any((1, 2))
        local[ids] = chosen
        return local
    return observe


def source_key():
    files = ("v38_models", "v38_motion", "v38_oracle", "v38_draws")
    return r.key_for(cv.source_key(), r.digest(Path(__file__)),
                     *(r.digest(ROOT/"v3_reports"/(f+".py")) for f in files))


verify = bind(cv.prev.verify, OUT=OUT, source_key=source_key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    run = bind(full.run, OUT=OUT, ARMS=ARMS, source_key=source_key, rerank=score)
    with exclusive(OUT/"run.lock"):
        r.require(len(full.status()) == 18, "Missing original replays")
        _, key = r.audit()
        for city, path in zip(CITIES, args.maps):
            cv.verify(city, path, key, ("D3",))
        with r.ZipFile(r.OUT/"v32_results.zip") as archive:
            for city, path in zip(CITIES, args.maps):
                run(city, path, archive, key)
                verify(city, path, key, ARMS)
        print("Verified all 18 V3.8f runs", flush=True)
        from v3_reports.v38f_report import export
        export(args.maps, key)


if __name__ == "__main__":
    main()
