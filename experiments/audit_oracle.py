"""Paired policy outcomes and candidate coverage on V3 states."""
import sys
from pathlib import Path
import numpy as np

from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.evaluate_temporal import paired
from experiments.train_ppo import OUT, SEEDS, read_replay, sample
from src.features.hdmap import read_map
from src.models.bicycle import DT, step, pursuit


def coverage(world, origin, pick):
    # Forecast points beyond the evaluation horizon cannot count.
    valid = np.arange(12)[:, None] + np.arange(6) < 12
    radius = np.linalg.norm(world - origin[:, None, None, None], axis=-1)
    crosses = ((radius >= 2) & valid[None, :, None]).any(-1)
    chosen = np.take_along_axis(crosses, pick[..., None], axis=2).squeeze(-1)
    return crosses.any(2), chosen


def response(trace, world, pick):
    # Execute all four alternatives from identical V3 states for one decision.
    initial = trace[:, :-1:5]
    state = np.repeat(initial.reshape(-1, 6), 4, axis=0)
    plans = world.reshape(-1, 6, 2)
    for tick in range(5):
        state = step(state, pursuit(state, plans, tick * DT))
    end = state.reshape(len(trace), 12, 4, 6)
    i, j = np.arange(len(trace))[:, None], np.arange(12)
    np.testing.assert_allclose(end[i, j, pick], trace[:, 5::5], atol=1e-6)
    travel = np.linalg.norm(end[..., :2] - initial[:, :, None, :2], axis=-1)
    return travel.max(2) - travel[i, j, pick]


def diagnostic(z, origin, reached, anchor):
    world, pick, ade = z["world"], z["pick"], z["ade"]
    any_plan, selected = coverage(world, origin, pick)
    extra = response(z["v3"], world, pick)
    i = np.arange(len(pick))
    a = ade[i, anchor]
    choice = pick[i, anchor]
    prior = z["prior_pick"]
    _, prior_cross = coverage(world, origin, prior)
    before = prior_cross[i, anchor]
    after = selected[i, anchor]
    fail = ~reached
    offered, used = any_plan.any(1), selected.any(1)
    misses = [fail & ~offered, fail & offered & ~used, fail & used]
    assert np.array_equal(np.sum(misses, axis=0), fail)
    return dict(initial_offer=any_plan[:, 0], initial_pick=selected[:, 0],
                anchor_offer=any_plan[i, anchor], anchor_pick=selected[i, anchor],
                anchor_prior=before, anchor_promoted=~before & after,
                anchor_suppressed=before & ~after, anchor_prior_ade=a[i, prior[i, anchor]],
                anchor_min_ade=a.min(1), anchor_v3_ade=a[i, choice],
                anchor_extra_travel=extra[i, anchor],
                ever_offer=offered, ever_pick=used,
                miss_no_offer=misses[0], miss_not_picked=misses[1],
                miss_picked=misses[2])


def main(path):
    d = read_replay("dev")
    masks = groups(d)
    ids = np.flatnonzero(masks["start"] | masks["hold"])
    data = sample(d, ids)
    parent = d["parent"][ids]
    times, truth = data["times"][:, 4:], data["poses"][:, 4:]
    origin = truth[:, 0, :2]
    radius = np.linalg.norm(truth[:, :, :2] - origin[:, None], axis=2)
    first = times[np.arange(len(ids)), (radius >= 2).argmax(1)]
    anchor = np.clip(np.ceil((first - 3) * 2), 0, 6).astype(int)
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    runs = {"v3": [], "oracle": [], "audit": []}
    for seed in SEEDS:
        with np.load(OUT / f"oracle_{seed}.npz") as z:
            np.testing.assert_array_equal(z["idx"], d["idx"][ids])
            for rule in ("v3", "oracle"):
                trace = z[rule]
                pose = align(trace, times)
                metrics = measure(pose, truth, data["boxes"], data["offsets"], rings, trace)
                peak = np.linalg.norm(pose[:, :, :2] - origin[:, None], axis=2).max(1)
                metrics["reaches_2m"] = (peak >= 2).astype(float)
                runs[rule].append(metrics)
            runs["audit"].append(diagnostic(z, origin, runs["v3"][-1]["reaches_2m"] > 0, anchor))
    rows, pairs = [], []
    for group in ("start", "hold"):
        g = masks[group][ids]
        means = {}
        for name, values in runs.items():
            means[name] = {k:np.mean([m[k] for m in values], axis=0) for k in values[0]}
            for seed, metrics in zip([*SEEDS, "mean"], values + [means[name]]):
                for k, v in metrics.items():
                    if group == "hold" and k.startswith("miss_"):
                        continue
                    rows.append([name, seed, group, k, g.sum(), len(set(parent[g])), v[g].mean()])
        for k, v in means["oracle"].items():
            diff = v[g] - means["v3"][k][g]
            pairs.append([group, k, *paired(diff, parent[g])])
        print(group, "truth reaches by 3s", (g & (first <= 3) & (radius.max(1) >= 2)).sum())
    save("oracle_scores", "model seed subset metric episodes drives value", rows)
    save("oracle_paired", "subset metric delta low high drives_lower", pairs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
