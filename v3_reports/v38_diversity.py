"""First decision diversity and cost sensitivity on the active diffusion branch."""
import csv
import numpy as np
import torch

from v3_reports.v34_full_report import write
from v3_reports.v38_draws import OUT, CITIES, SEEDS, r
from v3.status import ROOT

FIELDS = ("pair_ade_m", "pair_fde_m", "endpoint_diameter_m", "lateral_span_m",
          "map_varies", "traffic_varies", "either_varies", "medoid_to_M2",
          "M2_to_D1", "M2_to_D2", "M2_to_D3")


def measure(draws, a, b, road, cars):
    if draws.shape[1:] != (16, 6, 2) or not np.isfinite(draws).all():
        raise ValueError("Expected 16 finite trajectories of six waypoints")
    p = torch.from_numpy(draws)
    dist = torch.linalg.norm(p[:, :, None] - p[:, None], dim=-1)
    i, j = np.triu_indices(16, 1)
    pairs = dist.numpy()[:, i, j]
    gaps = dist.mean(-1).mean(2).numpy()
    fixed = a + b
    m2 = (gaps + fixed).argmin(1)
    x = (road - 1) * a
    y = (cars - 1) * b
    ma, mb = np.ptp(a, axis=1) > 0, np.ptp(np.rint(b), axis=1) > 0
    changed = [m2 != (gaps + cost).argmin(1) for cost in (fixed+x, fixed+y, fixed+x+y)]
    return np.column_stack([pairs.mean((1, 2)), pairs[:, :, -1].mean(1),
                            pairs[:, :, -1].max(1), np.ptp(draws[:, :, -1, 1], axis=1),
                            ma, mb, ma | mb, gaps.argmin(1) != m2, *changed])


def evaluate(city, seed, tokens):
    with np.load(OUT / f"{city}_{seed}.npz") as z:
        np.testing.assert_array_equal(z["T"], tokens)
        ids = z["ids"]
        if not np.all(np.diff(ids) > 0) or ids[0] < 0 or ids[-1] >= len(tokens):
            raise ValueError("Invalid active rows")
        args = [z[k] for k in ("draws", "map_cost", "traffic_cost", "road", "cars")]
        values = np.vstack([measure(*(x[i:i+256] for x in args)) for i in range(0,len(ids),256)])
        if len(values) != len(ids) or not np.isfinite(values).all():
            raise ValueError("Invalid measurements")
        with np.load(r.OUT / "v34_traces" / f"{city}_attention_{seed}.npz") as pilot:
            active = pilot["selected"][:, 0] >= 0
            rows = pilot["ids"][active]
            np.testing.assert_array_equal(np.isin(pilot["ids"], ids), active)
            ref = pilot["draws"][active, 0]
            delta = np.abs(args[0][np.searchsorted(ids, rows)] - ref)
            print(city, seed, "pilot active", len(rows), "max draw drift m", delta.max(initial=0))
            np.testing.assert_allclose(delta, 0, atol=1e-3)
    return ids, values


def case60(seed):
    """Inspect the preidentified Singapore failure on identical initial draws."""
    with np.load(OUT / f"singapore_{seed}.npz") as z:
        i, = np.flatnonzero(z["ids"] == 60)
        draws = torch.from_numpy(z["draws"][i])
        gaps = torch.linalg.norm(draws[:, None] - draws[None], dim=-1).mean(-1).mean(1).numpy()
        a, b = z["map_cost"][i], z["traffic_cost"][i]
        x, y = float(z["road"][i, 0]), float(z["cars"][i, 0])
        for arm, u, v in (("M2",1.,1.),("D1",x,1.),("D2",1.,y),("D3",x,y)):
            cost = gaps + (a+b+(u-1)*a+(v-1)*b)
            j = cost.argmin()
            yield [seed, arm, j, gaps[j], a[j], b[j], u, v, cost[j],
                   np.sort(cost)[1]-cost[j], *draws[j, -1].tolist()]


def main():
    torch.set_num_threads(2)
    with (ROOT / "results/v34_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    rows = []
    for city in CITIES:
        with np.load(ROOT / f"artifacts/v2/samples_{city}.npz") as data:
            tokens = data["T"]
        pilot = [int(x["clip_index"]) for x in cases if x["city"] == city]
        arrays = [evaluate(city, seed, tokens) for seed in SEEDS]
        ids = arrays[0][0]
        for ix, _ in arrays:
            np.testing.assert_array_equal(ix, ids)
        for group, mask in (("all", np.ones(len(tokens),bool)), ("remainder", ~np.isin(np.arange(len(tokens)),pilot))):
            for seed, v in [*zip(SEEDS, [x[1] for x in arrays]), ("pooled", np.vstack([x[1] for x in arrays]))]:
                reps = 3 if seed == "pooled" else 1
                chosen = v[np.tile(mask[ids], reps)]
                for field, values in zip(FIELDS, chosen.T):
                    rows.append([city, group, seed, mask.sum(), mask[ids].sum(), len(values),
                                 field, values.mean(), *np.quantile(values, [.1,.5,.9]),
                                 int(values.sum()) if field in FIELDS[4:] else ""])
    write("v38a_diversity.csv", "city cohort seed clips active_clips clip_seed_pairs metric mean p10 median p90 count", rows)
    write("v38a_case60.csv", "seed arm index medoid_cost map_cost traffic_cost map_scale traffic_scale total margin end_x end_y", [row for s in SEEDS for row in case60(s)])
    print("Exported", len(rows), "descriptive rows")


if __name__ == "__main__":
    main()

