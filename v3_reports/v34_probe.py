"""Offline first-exit counterfactual. No counterfactual state after replanning is scored."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.evaluation.replay import align, contacts, off_map
from src.models.bicycle import step, world_plan
from v3_reports.v34_trace import CITIES, ROOT, OUT, r, subset


def interval(t):
    # At exactly 0.5 s the preceding plan produced the state.
    return int(np.clip(np.ceil(t * 2) - 1, 0, 11))


def classify(flags, hit, selected):
    """Separate waypoint coverage, executed departures and recorded overlaps."""
    if flags.shape[0] != 16 or flags.shape[1] <= 6 or hit.shape != (16,) or not 0 <= selected < 16:
        raise ValueError("Invalid candidate batch")
    departed = flags[:, 6:].any(1)
    if not departed[selected]:
        raise ValueError("Selected plan did not reproduce departure")
    usable = ~departed & ~hit
    inside = ~flags[:, :6].any(1)

    def ids(mask):
        return "|".join(map(str, np.flatnonzero(mask)))

    return dict(selected_inside=int(inside[selected]), plans_inside=int(inside.sum()),
                alternatives=int(usable.sum()), inside_alternatives=int((inside & usable).sum()),
                map_only_count=int((~departed).sum()), usable_ids=ids(usable),
                inside_ids=ids(inside), overlap_ids=ids(hit), departure_ids=ids(departed))


def events(city):
    with (ROOT/"results/v34_cases.csv").open() as f:
        cases = {int(c["clip_index"]): c for c in csv.DictReader(f) if c["city"] == city}
    for seed in (17, 37, 73):
        pair = {}
        for mode in ("flat", "attention"):
            with np.load(OUT/f"{city}_{mode}_{seed}.npz") as z:
                pair[mode] = dict(z)
        np.testing.assert_array_equal(pair["flat"]["ids"], pair["attention"]["ids"])
        np.testing.assert_array_equal(pair["flat"]["ids"], sorted(cases))
        for j, idx in enumerate(pair["flat"]["ids"]):
            case = cases[idx]
            if str(seed) not in case["seeds"].split("|"):
                continue
            mode = "attention" if case["change"] == "added" else "flat"
            z = pair[mode]
            row = dict(city=city, clip=int(idx), seed=seed, exiting_model=mode, turn=case["turn"])
            for name, p in pair.items():
                actual = p["outside"][j, 1:].any()
                if bool(p["off_map"][j]) != (name == mode):
                    raise ValueError("Case list disagrees with original replay")
                if actual != bool(p["off_map"][j]):
                    row["status"] = "not_reproduced"
            if "status" in row:
                yield row, None
                continue
            frame = 1 + np.flatnonzero(z["outside"][j, 1:])[0]
            time = z["times"][j, frame]
            k = interval(time)
            selected = int(z["selected"][j, k])
            row.update(first_exit_s=round(float(time), 5), plan_tick=k*5, selected=selected)
            if selected < 0:
                row["status"] = "fallback"
                yield row, None
                continue
            row["status"] = "diffusion"
            yield row, (z["trace"][j], z["draws"][j, k], z["times"][j])


def probe(city, path):
    r.check_map(path, city)
    d = r.load(city)
    layers, _ = r.index_for(path, city)
    rings = list(layers[1].values()) + layers[2]
    area = r.mpc.Drivable(rings)
    rows, batches = [], {}
    for row, payload in events(city):
        rows.append(row)
        if payload is not None:
            batches.setdefault(row["plan_tick"], []).append((row, payload))
    points, records = [], []
    for tick, batch in sorted(batches.items()):
        ids = np.repeat([row["clip"] for row, _ in batch], 16)
        sub = subset(d, ids)
        executor = r.mpc_hold.make("H2", area, r.mpc_hold.Traffic(
            sub["boxes"], sub["offsets"], sub["times"]), r.CONFIG)
        trace = np.repeat(np.stack([v[0] for _, v in batch]), 16, axis=0)
        local = np.concatenate([v[1] for _, v in batch])
        plans = world_plan(trace[:, tick, :3], local)
        for t in range(tick, tick+5):
            trace[:, t+1] = step(trace[:, t], executor(trace[:, t], plans, t))
        times = sub["times"][:, 4:]
        aligned = align(trace, times)
        hits = contacts(aligned, sub["boxes"], sub["offsets"])
        for i, (row, (original, _, ts)) in enumerate(batch):
            block = slice(i*16, (i+1)*16)
            chosen = row["selected"]
            np.testing.assert_array_equal(ts, times[i*16])
            np.testing.assert_allclose(trace[i*16+chosen, tick:tick+6],
                                       original[tick:tick+6], atol=1e-8, rtol=0)
            mask = (ts > tick/10) & ((ts <= (tick+5)/10) | (tick == 55))
            xy = aligned[block][:, mask, :2]
            points.append(np.concatenate([plans[block], xy], axis=1).reshape(-1, 2))
            records.append((row, hits[block][:, mask].any(1), len(points[-1])))
    if points:
        outside = off_map(np.concatenate(points)[None], rings)[0]
        start = 0
        for row, hit, size in records:
            flags = outside[start:start+size].reshape(16, -1)
            start += size
            row.update(classify(flags, hit, row["selected"]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    rows = []
    for city, path in zip(CITIES, args.maps):
        rows.extend(probe(city, path))
        print(city, len(rows), "cumulative events", flush=True)
    with (ROOT/"results/v34_first_exit.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
