"""Render a single Boston development replay from local research artifacts."""
import argparse
from pathlib import Path

import numpy as np

DEFAULT = "dfa6f3c41e105d7c"


def extract(path, token, seed):
    import torch
    from experiments import history57 as h
    from src.datasets.replay import subset
    from src.models.bicycle import world_plan
    from src.evaluation.replay import align

    if not path.is_file():
        raise FileNotFoundError(path)
    torch.set_num_threads(2)
    gate, full = h.inputs()
    mask = full["T"] == token
    if mask.sum() != 1:
        raise ValueError("Expected one matching Boston development token")
    i = int(mask.argmax())
    d = subset(full, mask)
    poses, times = d["poses"][0], d["times"][0]
    with np.load(h.DIR / "dev.npz") as z:
        np.testing.assert_equal(z["split"].item(), h.digest())
        np.testing.assert_array_equal(z["parent"], full["parent"])
        np.testing.assert_array_equal(z["truth"], h.logged_xy(full["times"], full["poses"], 4).astype("f4"))
        candidates = z[f"pred{seed}"][i]

    class Recorder(h.StartPolicy):
        def plan(self, mode, pose, raw, actors):
            local = super().plan(mode, pose, raw, actors)
            self.plans.append(world_plan(pose, local)[0])
            self.leads.append(raw[0, 12:15].copy())
            return local

    policy = Recorder(gate, seed, path, "lead")
    policy.variant, policy.plans, policy.leads = "weighted", [], []
    policy.net = h.load_model(h.Expert(), h.DIR / f"h57_{seed}.pt", seed=seed, split=h.digest())
    trace = h.run(policy, "greedy", poses[None, :5], times[None, :5], d["boxes"], d["offsets"])
    active = np.stack(policy.active, 1)[0]
    errors = []
    for name in ("h56_base", "h57_weighted"):
        with np.load(h.DIR / f"{name}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"], full["T"])
            np.testing.assert_equal((z["seed"].item(), z["split"].item(), z["mode"].item()),
                                    (seed, h.digest(), name.split("_")[1]))
            if name == "h56_base":
                base = z["trace"][i]
                state = base[None]
            else:
                np.testing.assert_array_equal(active, z["active"][i])
                np.testing.assert_allclose(policy.first[0], z["first"][i], atol=1e-4, rtol=0)
                state = trace
            xy = align(state, times[None, 4:])[0, 1:, :2]
            error = np.linalg.norm(xy - poses[5:, :2], axis=1).mean()
            np.testing.assert_allclose(error, z["mean_error"][i], atol=1e-3, rtol=0)
            errors.append(error)
    print(token, "base / weighted mean errors (m)", errors, flush=True)
    lines, areas = policy.layers[:2]
    # Keep lane polygons, excluding the overlapping virtual connector surfaces.
    shapes = {}
    for name, layer in (("lane", areas), ("line", lines)):
        for key, points in layer.items():
            if key < 0 and name == "lane":
                continue
            xy = points[0] if isinstance(points, tuple) else points
            if np.all(xy.min(0) < poses[4, :2]+65) and np.all(xy.max(0) > poses[4, :2]-65):
                shapes[f"{name}_{key}"] = xy
    if not shapes:
        raise ValueError("No nearby lanes. Check the Boston map.")
    return dict(token=token, seed=seed, times=times, poses=poses, base=base, trace=trace[0],
                plans=np.array(policy.plans), active=active, leads=np.array(policy.leads),
                candidates=candidates, errors=errors, boxes=d["boxes"], offsets=d["offsets"], **shapes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True, help="Boston map.gpkg")
    parser.add_argument("--token", default=DEFAULT)
    parser.add_argument("--seed", type=int, choices=(17, 37, 73), default=17)
    parser.add_argument("--out", type=Path, default=Path("artifacts/demo"))
    args = parser.parse_args()
    from src.visualization.replay import render
    render(extract(args.map, args.token, args.seed), args.out)


if __name__ == "__main__":
    main()
