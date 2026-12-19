"""Earlier waypoint coverage, conditional on the original replay state. No H2 rollout."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.evaluation.replay import off_map
from src.models.bicycle import world_plan
from v3_reports.v34_trace import CITIES, ROOT, OUT, r


def history(city, path, events):
    r.check_map(path, city)
    layers, _ = r.index_for(path, city)
    rings = list(layers[1].values()) + layers[2]
    rows, blocks = [], []
    cache = {}
    for event in events:
        if event["city"] != city or event["status"] != "diffusion":
            continue
        name = f'{city}_{event["exiting_model"]}_{event["seed"]}.npz'
        if name not in cache:
            with np.load(OUT/name) as data:
                cache[name] = dict(data)
        z = cache[name]
        i, = np.flatnonzero(z["ids"] == int(event["clip"]))
        last = int(event["plan_tick"]) // 5
        for lag in range(min(last, 5)+1):
            k = last-lag
            sel = int(z["selected"][i, k])
            row = {f: event[f] for f in ("city", "clip", "seed", "exiting_model")}
            row.update(lag_s=lag/2, selected=sel, plans_inside="", selected_inside="")
            rows.append(row)
            if sel >= 0:
                pose = np.repeat(z["trace"][i, 5*k, :3][None], 16, axis=0)
                blocks.append(world_plan(pose, z["draws"][i, k]))
    masks = iter(~off_map(np.concatenate(blocks), rings).any(1).reshape(-1, 16))
    for row in rows:
        if row["selected"] >= 0:
            valid = next(masks)
            row.update(plans_inside=int(valid.sum()), selected_inside=int(valid[row["selected"]]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path, nargs=2)
    args = parser.parse_args()
    with (ROOT/"results/v34_first_exit.csv").open() as f:
        events = list(csv.DictReader(f))
    rows = [row for city, path in zip(CITIES, args.maps) for row in history(city, path, events)]
    baseline = [(int(e["plans_inside"]), int(e["selected_inside"])) for e in events
                if e["status"] == "diffusion"]
    if baseline != [(v["plans_inside"], v["selected_inside"]) for v in rows if not v["lag_s"]]:
        raise ValueError("Coverage disagrees with first-exit audit")
    with (ROOT/"results/v34_history.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
