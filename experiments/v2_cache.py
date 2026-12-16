"""Open-loop samples for P1 training and development (docs/v2_dev.md).

    python -m experiments.v2_cache MAP SET

SET is boston or singapore (development), train0 to train3 (Boston training parts) or pit0 to
pit3 (Pittsburgh training parts). Needs the
set's replay cache, traffic light cache and routes (experiments/v2_routes.py). Writes
artifacts/v2/samples_{SET}.npz, the city's lane segment table artifacts/v2/segments_{city}.npz,
and results/v2_cache_{SET}.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.v2_data import FOLDER, REPO, check_map, city, load, read_routes, signals
from src.datasets.route import read_groups
from src.datasets.scene_context import Lights, MapIndex
from src.datasets.v2_samples import TICKS, build
from src.features.hdmap import read_map


def segment_table(index, name):
    """Write the lane segment table once per city and return its hash."""
    path = FOLDER/f"segments_{city(name)}.npz"
    arrays = dict(points=index.points, heading=index.heading, key=index.key, group=index.group)
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays.values())).hexdigest()
    if path.exists():
        with np.load(path) as z:
            old = hashlib.sha256(b"".join(np.ascontiguousarray(z[k]).tobytes() for k in arrays)).hexdigest()
        if old != digest:
            raise SystemExit(f"{path.name} exists and differs from this map's segments")
    else:
        np.savez(path, sha256=digest, **arrays)
    return digest


def main(map_path, name):
    map_path = Path(map_path)
    check_map(map_path, city(name))
    d = load(name)
    layers = read_map(map_path)
    index = MapIndex.build(layers[0], read_groups(map_path))
    lights = Lights.load(signals(name), d)
    routes = read_routes(name, d)
    FOLDER.mkdir(parents=True, exist_ok=True)
    digest = segment_table(index, name)
    samples = build(d, index, lights, routes)
    out = FOLDER/f"samples_{name}.npz"
    np.savez_compressed(out, T=d["T"], parent=d["parent"], segments_sha256=digest, **samples)
    final = np.linalg.norm(samples["target"][:, -1], axis=1)
    flags = samples["lane_flags"]
    record = dict(
        set=name, clips=int(len(d["T"])), drives=int(len(set(d["parent"]))), ticks=list(TICKS),
        samples=int(len(final)), megabytes=round(out.stat().st_size/1e6, 1),
        mean_vehicles=round(float(samples["agent_mask"].sum(1).mean()), 2),
        mean_lane_segments=round(float((samples["segments"] >= 0).sum(1).mean()), 2),
        share_with_route_segment=float(flags[..., 3].any(1).mean()),
        share_with_red_or_green=float(flags[..., 1:3].any((1, 2)).mean()),
        share_final_under_half_metre=float((final < .5).mean()),
        final_displacement_m=dict(mean=round(float(final.mean()), 3), p90=round(float(np.percentile(final, 90)), 3)))
    path = REPO/"results"/f"v2_cache_{name}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print("wrote", out.relative_to(REPO), "and", path.relative_to(REPO))


if __name__ == "__main__":
    main(*sys.argv[1:])
