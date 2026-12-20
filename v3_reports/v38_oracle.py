"""V3.8b first-step development diagnostic. Targets never enter a deployable score."""
import csv
import numpy as np
import torch

from experiments.evaluate_temporal import paired
from src.datasets.replay import logged_xy
from v3_reports.v34_full_report import write
from v3_reports.v38_draws import CITIES, OUT, SEEDS, r
from v3.status import ROOT


def select(draws, a, b, road, cars):
    n = len(draws)
    if draws.shape != (n, 16, 6, 2) or a.shape != (n, 16) or b.shape != a.shape:
        raise ValueError("Wrong plan or penalty dimensions")
    if road.shape != (n, 1) or cars.shape != road.shape:
        raise ValueError("Wrong scale dimensions")
    if not all(np.isfinite(x).all() for x in (draws, a, b, road, cars)):
        raise ValueError("Nonfinite candidate data")
    pieces = []
    for i in range(0, n, 256):
        p = torch.from_numpy(draws[i:i+256])
        pieces.append(torch.linalg.norm(p[:, :, None]-p[:, None], dim=-1).mean(-1).mean(2).numpy())
    gaps = np.vstack(pieces)
    fixed = a+b
    dynamic = fixed + (road-1)*a + (cars-1)*b
    return dict(medoid=gaps.argmin(1), m2=(gaps+fixed).argmin(1),
                d3=(gaps+dynamic).argmin(1))


def eligible(a, b, chosen):
    i = np.arange(len(chosen))
    return ((a <= a[i, chosen, None]+1e-6) & (b <= b[i, chosen, None]+1e-6))


def evaluate(draws, target, choices, allowed=None):
    if target.shape != (len(draws), 6, 2) or not np.isfinite(target).all():
        raise ValueError("Invalid target")
    errors = np.linalg.norm(draws.astype(float)-target[:, None], axis=-1)
    ade, fde = errors.mean(2), errors[:, :, -1]
    idx = np.arange(len(draws))
    oracle = ade.argmin(1)
    out = {}
    for name, chosen in dict(choices, oracle=oracle).items():
        out[name+"_ade"] = ade[idx, chosen]
        out[name+"_fde"] = fde[idx, chosen]
    if allowed is not None:
        if allowed.shape != ade.shape or not allowed[idx, choices["m2"]].all():
            raise ValueError("M2 must remain feasible")
        out["restricted_ade"] = np.where(allowed, ade, np.inf).min(1)
        out["restricted_gap"] = out["m2_ade"] - out["restricted_ade"]
    out["gap"] = out["m2_ade"] - out["oracle_ade"]
    out["m2_best"] = (out["gap"] <= 1e-6).astype(float)
    out["within_10cm"] = (out["gap"] <= .1).astype(float)
    out["m2_miss"] = (out["m2_fde"] > 2).astype(float)
    out["all_miss"] = (fde.min(1) > 2).astype(float)
    out["min_fde"] = fde.min(1)
    for k in (1,4,8):
        out[f"best{k}"] = ade[:, :k].min(1)
    return out, oracle


def inputs(city, d):
    p, t = d["poses"], d["times"]
    if not np.all(np.diff(t, axis=1) > 0) or not np.all(t[:, -1]-t[:, 4] >= 3.):
        raise ValueError("Invalid time coverage")
    np.testing.assert_allclose(t[:, 4], 0, atol=1e-6)
    target = logged_xy(t, p, 4)
    v = np.linalg.norm(p[:, 4, :2]-p[:, 3, :2], axis=1) / (-t[:, 3])
    with np.load(ROOT/f"artifacts/v2/samples_{city}.npz") as z:
        for k in ("T","parent"):
            np.testing.assert_array_equal(z[k], d[k])
        rows = z["tick"] == 0
        np.testing.assert_array_equal(z["clip"][rows], np.arange(len(v)))
        np.testing.assert_array_equal(z["pose"][rows], p[:,4])
        np.testing.assert_allclose(z["target"][rows], target, atol=1e-5, rtol=0)
    return np.flatnonzero(v.astype(np.float32) >= 2/3), target, v


def groups(city, d, v, pilots):
    p, t = d["poses"], d["times"]
    rest = ~np.isin(np.arange(len(v)), [int(x["clip_index"]) for x in pilots if x["city"] == city])
    end = np.linalg.norm(p[:,34,:2]-p[:,29,:2], axis=1)/(t[:,34]-t[:,29])
    turn = np.abs(np.angle(np.exp(1j*(p[:,34,2]-p[:,4,2])))) >= np.pi/6
    return dict(all=np.ones(len(v), bool), remainder=rest, turn=rest & turn,
                slowing=rest & (v-end>1), stop=rest & (v>=1) & (end<.5),
                other=rest & ~turn & (v-end<=1) & ~((v>=1) & (end<.5)))


def main():
    torch.set_num_threads(2)
    with (ROOT/"results/v34_cases.csv").open() as f:
        pilots = list(csv.DictReader(f))
    with (ROOT/"results/v38a_diversity.csv").open() as f:
        checks = {(x["city"],x["seed"],x["metric"]): int(x["count"]) for x in csv.DictReader(f)
                  if x["cohort"] == "all" and x["count"]}
    rows, case = [], []
    for city in CITIES:
        d = r.load(city)
        ids, truth, v = inputs(city, d)
        masks = groups(city, d, v, pilots)
        metrics = []
        for seed in SEEDS:
            with np.load(OUT/f"{city}_{seed}.npz") as z:
                np.testing.assert_array_equal(z["T"], d["T"])
                np.testing.assert_array_equal(z["ids"], ids)
                draws, a, b, road, cars = (z[k] for k in ("draws","map_cost","traffic_cost","road","cars"))
            picks = select(draws, a, b, road, cars)
            for k, key in (("medoid","medoid_to_M2"),("d3","M2_to_D3")):
                if (picks[k] != picks["m2"]).sum() != checks[city,str(seed),key]:
                    raise ValueError("V3.8a disagreement")
            values, oracle = evaluate(draws, truth[ids], picks, eligible(a, b, picks["m2"]))
            i = np.arange(len(ids))
            values["oracle_higher_map_cost"] = (a[i,oracle] > a[i,picks["m2"]]).astype(float)
            values["oracle_higher_traffic_cost"] = (b[i,oracle] > b[i,picks["m2"]]+1e-6).astype(float)
            metrics.append(values)
            if city == "singapore":
                j, = np.flatnonzero(ids == 60)
                for k, chosen in dict(picks, oracle=oracle).items():
                    case.append([seed,k,chosen[j],values[k+"_ade"][j],values[k+"_fde"][j]])
        for name, mask in masks.items():
            use = mask[ids]
            if not use.any():
                continue
            parents = d["parent"][ids[use]]
            for metric in metrics[0]:
                values = np.stack([m[metric][use] for m in metrics])
                mean, low, high, _ = paired(values.mean(0), parents)
                rows.append([city,name,metric,int(use.sum()),len(set(parents)),mean,low,high,*values.mean(1)])
        print(city, len(ids), "active clips verified", flush=True)
        del d
    write("v38b_oracle.csv", "city cohort metric clips drives mean low high seed17 seed37 seed73", rows)
    write("v38b_case60.csv", "seed method index ade_m fde_m", case)
    print(len(rows), "rows exported")


if __name__ == "__main__":
    main()

