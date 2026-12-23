"""Private V3.8j pilot bundle. Run from the repository, never commit its contents."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from src.datasets.route import read_groups
from src.evaluation.replay import groups
from v3_reports.v34_trace import subset
from v3_reports import v38i_full as i
from v3_reports import v38j_pilot as pilot


def pack_geometry(parts):
    rings = [p if isinstance(p, tuple) else (p,) for p in parts]
    flat = [ring for part in rings for ring in part]
    return dict(xy=np.vstack(flat), sizes=np.array(list(map(len, flat))),
                counts=np.array(list(map(len, rings))))


def select(data):
    rng = np.random.default_rng(3810)
    masks = groups(data)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(masks[k]), n, replace=False)
                                   for k, n in (("moving", 40), ("hold", 8),
                                                ("start", 8), ("creep", 8))]))


def build(path):
    r = i.r
    torch.set_num_threads(2)
    city, seed = "boston", 17
    _, key = r.audit()
    i.cv.verify(city, path, key, ("D3",))
    check = i.bind(i.verify, SEEDS=(seed,))
    check(city, path, key, i.ARMS)
    data = r.load(city)
    ids = select(data)
    v = r.r0_planner(seed, path, data)
    with ZipFile(r.OUT/"v32_results.zip") as archive:
        model, _ = r.read_model(archive, "attention", seed, key)
    dest = r.OUT/"v38j"
    dest.mkdir(exist_ok=True)
    torch.save(dict(attention=model.state_dict(), quadratic=v.models[0].net.state_dict(),
                    linear=v.models[1].state_dict(), hard=v.hard.state_dict(),
                    weighted=v.weighted.state_dict()), dest/"weights.pt")
    lines, areas, junctions, graph = v.layers
    metadata = dict(lines=list(lines), areas=list(areas), graph=graph, groups=read_groups(path),
                    routes=[list(route) for route in r.read_routes(city, data)])
    metadata["routes"] = [metadata["routes"][j] for j in ids]
    lights = r.Lights.load(r.signals(city), data)
    remap = {int(j): pos for pos, j in enumerate(ids)}
    metadata["lights"] = [[remap[j], t, c, value] for (j,t,c),value in lights.states.items() if j in remap]
    (dest/"map.json").write_text(json.dumps(metadata), encoding="utf8")
    np.savez(dest/"geometry.npz", **pack_geometry([*lines.values(), *areas.values(), *junctions]))
    ref = {}
    for arm in i.ARMS:
        with np.load(i.OUT/f"{city}_{arm}_{seed}.npz") as z:
            for metric in pilot.METRICS:
                ref[arm+metric] = z[metric][ids]
    np.savez(dest/"pilot.npz", ids=ids, **subset(data,ids), a=v.models[0].a, c=v.models[0].c,
             **{k:val for k,val in v.gate.items() if k.startswith("lead")}, **ref)
    root = Path(__file__).resolve().parents[1]
    files = {name:dest/name for name in ("weights.pt", "pilot.npz", "map.json", "geometry.npz")}
    for config in ("default", "boston", "singapore", "start_expert"):
        name = f"configs/{config}.yaml"
        files[name] = root/name
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] not in ("src","experiments","v3","v3_reports","tools"):
            continue
        if getattr(module, "__file__", None):
            file = Path(module.__file__).resolve()
            if file.is_relative_to(root) and file.suffix == ".py":
                files[file.relative_to(root).as_posix()] = file
    target = dest/"v38j_pilot.zip"
    with ZipFile(target.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for name, file in sorted(files.items()):
            z.write(file, name)
        z.writestr("manifest.json",json.dumps({k:hashlib.sha256(v.read_bytes()).hexdigest()
                                              for k,v in files.items()},sort_keys=True))
    target.with_suffix(".tmp").replace(target)
    print(target, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("boston_map", type=Path)
    build(parser.parse_args().boston_map)

