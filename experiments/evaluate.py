from src.evaluation.metrics import displacement
from src.settings import OUT, CFG, ROOT

"""Evaluate fixed models on nuScenes validation and nuPlan external logs."""
import numpy as np, csv
from pathlib import Path

out = OUT
ref = {
    (int(r["seed"]), r["slice"]): r
    for r in csv.DictReader(
        (ROOT / "results/ablation_results.csv").open(encoding="utf-8-sig")
    )
    if r["model"] == "motion"
}
rows = []
for source in ["source_val", "target"]:
    with np.load(out / (source + ".npz")) as z:
        data = dict(z)
    if source == "target":
        keep = data["partition"] == "external"
        assert not set(data["parent"][keep]) & set(data["parent"][~keep])
        for mask in [keep, ~keep]:
            print(
                "partition",
                *[len(set(data[k][mask])) for k in ("parent", "log", "S")],
                int(mask.sum()),
            )
        data = {k: v[keep] for k, v in data.items()}
    X, Y, B, S, T, dec = [data[k] for k in ("X", "Y", "B", "S", "T", "dec")]
    assert X.shape == (len(Y), 21)
    lead = X[:, 12] > 0
    assert np.all(~dec | lead)
    assert np.all((X[lead, 13] > 0) & (X[lead, 13] < 40) & (abs(X[lead, 14]) < 2))
    groups = {
        "all": np.ones(len(Y), bool),
        "lead_deceleration": dec,
        "lead": lead,
        "no_lead": ~lead,
    }
    if source == "target":
        groups.update({k: data["city"] == k for k in np.unique(data["city"])})
    speed = np.linalg.norm(X[:, 6:8], axis=1) / X[:, 11]
    groups.update({"ego_below_0.5": speed < 0.5, "ego_at_least_0.5": speed >= 0.5})
    errs = {"CV": displacement(B, Y)}
    for seed in CFG["seeds"]:
        with np.load(out / f"motion_{seed}.npz") as p:
            x = (X - p["mean"]) / np.maximum(p["std"], 0.01)
            y = B + (
                (np.tanh(x @ p["w"] + p["b"]) @ p["u"] + p["c"]) * p["scale"]
            ).reshape(-1, 6, 2)
        errs[str(seed)] = displacement(y, Y)
    errs["mean"] = np.mean([errs[str(s)] for s in (17, 37, 73)], axis=0)
    for name, m in groups.items():
        for model, e in errs.items():
            a, f = e[m].mean(), e[m, -1].mean()
            if (
                source == "source_val"
                and model.isdigit()
                and name in ("all", "lead_deceleration")
            ):
                r = ref[int(model), name]
                assert np.allclose(
                    [a, f], [float(r["ADE_m"]), float(r["FDE_m"])], rtol=0, atol=1e-8
                )
            rows.append([source, name, model, m.sum(), len(set(S[m])), a, f])
            if model in ("CV", "mean"):
                print(source, name, model, m.sum(), round(a, 5), round(f, 5))
    if source == "target":
        with (out / "external_windows.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "city",
                    "log",
                    "scene",
                    "lidar_pc",
                    "candidate",
                    "ego_decel_with_candidate",
                    "CV_ADE",
                    "CV_FDE",
                    "motion_ADE",
                    "motion_FDE",
                ]
            )
            w.writerows(
                zip(
                    data["city"],
                    data["log"],
                    S,
                    T,
                    data["lead"],
                    dec,
                    errs["CV"].mean(1),
                    errs["CV"][:, -1],
                    errs["mean"].mean(1),
                    errs["mean"][:, -1],
                )
            )
        for key in ["all", "lead_deceleration"]:
            m = groups[key]
            diff = (errs["mean"] - errs["CV"]).mean(1)
            pairs = np.array(
                [
                    (diff[q].sum(), q.sum())
                    for k in np.unique(data["parent"][m])
                    for q in [m & (data["parent"] == k)]
                ]
            )
            draws = np.random.default_rng(2026).integers(
                len(pairs), size=(10000, len(pairs))
            )
            sums = pairs[draws].sum(1)
            print(
                key,
                len(pairs),
                "log bootstrap 95% delta ADE",
                np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975]),
            )
with (out / "metrics.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["data", "slice", "model_or_seed", "windows", "scenes", "ADE_m", "FDE_m"]
    )
    w.writerows(rows)
