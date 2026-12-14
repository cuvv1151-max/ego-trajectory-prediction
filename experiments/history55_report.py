"""Paired development scores, including exact reuse of fixed-policy traces."""
import numpy as np

from experiments.history55 import (inputs, choose, features, scores, FEATURES, DIR,
    observations, SEEDS, METRICS, digest, groups)
from experiments.bottleneck import labels, paired, save
from experiments.history5 import read


def diagnostics(gate, x, g):
    rows, desc = [], []
    for split, a, start, hold in (("train", gate["x"], gate["y"] == 1, gate["y"] == 0),
                                  ("dev", x, g["start"], g["hold"])):
        for group, use in (("start", start), ("hold", hold)):
            for j, key in enumerate(FEATURES):
                valid = use.copy()
                if key in ("gap", "lateral", "pair", "trend_valid"):
                    valid &= a[:, 5] == 1
                if key in ("relative", "lead_speed", "moving"):
                    valid &= a[:, 8] == 1
                if key == "trend":
                    valid &= a[:, 12] == 1
                desc.append([split, group, key, valid.sum(), a[valid, j].mean()])
        for name in ("ego", "lead"):
            p = scores(a, gate, name)
            pos, neg = p[start], p[hold]
            auc = ((pos[:, None] > neg).mean() + .5*(pos[:, None] == neg).mean())
            for cut in gate[name+"cut"]:
                rows.append([split, name, cut, auc, (pos > cut).mean(), (neg > cut).mean(),
                             (pos > cut).sum(), (neg > cut).sum()])
    save("history55_features", "split group feature n mean", desc)
    save("history55_gate", "split gate threshold auc recall fpr tp fp", rows)


def main():
    gate, d = inputs()
    g = groups(d)
    extra = labels(d, read(["dev"]))
    for k in ("start", "hold"):
        np.testing.assert_array_equal(g[k], extra[k])
    g.update({k: extra[k] for k in ("slowing", "turn", "stop")})
    raw, _ = observations(d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"], range(5))
    x = features(raw)
    diagnostics(gate, x, g)
    runs = {}
    for seed in SEEDS:
        data = {}
        for base in ("quadratic", "linear"):
            with np.load(DIR/f"h54_{base}_{seed}.npz") as z:
                assert (z["split"].item(), z["seed"].item(), z["kind"].item()) == (digest(), seed, base)
                np.testing.assert_array_equal(z["T"], d["T"])
                data[base] = {k:z[k] for k in ("ade", *METRICS)}
        for name in ("ego", "lead"):
            for level, suffix in enumerate(("_fixed", "_strict")):
                mask = choose(x, gate, name, level)
                data[name+suffix] = {k:np.where(mask, data["linear"][k], v)
                                     for k, v in data["quadratic"].items()}
            with np.load(DIR/f"h55_{name}_{seed}.npz") as a:
                assert (a["split"].item(), a["seed"].item(), a["mode"].item()) == (digest(), seed, name)
                np.testing.assert_array_equal(a["T"], d["T"])
                for k in ("cut", "b"):
                    np.testing.assert_array_equal(a[k], gate[name+k])
                active = a["active"]
                assert active.shape == (12, len(x))
                np.testing.assert_array_equal(active[0], choose(x, gate, name))
                data[name] = dict(ade=data[name+"_fixed"]["ade"], **{k:a[k] for k in METRICS})
                data[name]["ever"] = active.any(0)
                data[name]["trigger_cross"] = active.any(0) & (a["reaches_2m"] > 0)
                data[name]["trigger_early"] = active[:6].any(0)
                data[name]["trigger_late_only"] = ~active[:6].any(0) & active[6:].any(0)
                data[name]["early_cross"] = active[:6].any(0) & (a["reaches_2m"] > 0)
                data[name]["switch"] = (active[1:] != active[:-1]).sum(0)
                for k in METRICS:
                    np.testing.assert_allclose(a[k][~active.any(0)], data["quadratic"][k][~active.any(0)], atol=1e-6)
        for mode, items in data.items():
            for k, v in items.items():
                assert v.shape == (len(x),) and np.isfinite(v).all()
                runs.setdefault((mode, k), []).append(v)
    rows, pairs = [], []
    for group, use in g.items():
        means = {key: np.stack(v).astype(float)[:, use] for key, v in runs.items()}
        for (mode, k), v in means.items():
            if k == "reaches_2m" and group not in ("start", "hold", "creep"):
                continue
            avg = v.mean(0)
            for s, row in zip((*SEEDS,"mean"), [*v, avg]):
                rows.append([group, k, mode, s, len(row), row.mean()])
            refs = ["quadratic"] if mode != "quadratic" else []
            if mode.startswith("lead"):
                refs.append(mode.replace("lead", "ego"))
            if mode in ("lead", "ego"):
                refs.append(mode+"_fixed")
            for ref in refs:
                if (ref, k) in means:
                    delta = avg - means[ref, k].mean(0)
                    pairs.append([group, k, mode, ref, *paired(delta, d["parent"][use])])
    save("history55_scores", "subset metric mode seed n value", rows)
    save("history55_pairs", "subset metric mode ref delta lo hi negative_drives", pairs)


if __name__ == "__main__":
    main()
