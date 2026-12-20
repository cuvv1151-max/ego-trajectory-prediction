"""V3.8h. Paired development sample plus separate CA regression cases."""
import argparse
from pathlib import Path
import numpy as np

from src.evaluation.replay import groups
from v3.checkpoint import memo
from tools.round9_batch import exclusive

CACHE = Path(__file__).resolve().parents[1]/"artifacts/v3/v38h"
from v3_reports.v38g_cases import f, record, subset, Rows
from v3_reports.v38h_maps import Maps, CITIES, ARMS, SEEDS, pilots, r, write


def sample(parents, excluded):
    rng = np.random.default_rng(3808)
    return np.array([rng.choice(np.flatnonzero(parents==p))
                     for p in np.setdiff1d(parents,parents[list(excluded)])],dtype=int)


def run(city,path,archive,key):
    f.cv.verify(city,path,key,("D3",))
    special = pilots() if city=="singapore" else {}
    if special:
        f.verify(city,path,key,("ca",))
    data = r.load(city)
    layers,index = r.index_for(path,city)
    rings = list(layers[1].values())+layers[2]
    maps = Maps(rings)
    lights = r.Lights.load(r.signals(city),data)
    routes = r.read_routes(city,data)
    jobs = [("dev",17,"cv",sample(data["parent"],special))]
    for seed in SEEDS:
        ids = np.array([i for i,s in special.items() if s==seed])
        if len(ids):
            jobs.append(("case",seed,"ca",ids))
    rows = []
    for group,seed,traffic,ids in jobs:
        d = subset(data,ids)
        masks = groups(d)
        model,_ = r.read_model(archive,"attention",seed,key)
        folder,tag = (f.cv.OUT,"D3") if traffic=="cv" else (f.OUT,"ca")
        with np.load(folder/f"{city}_{tag}_{seed}.npz") as z:
            source = r.key_for(str(z["signature"]), f.source_key(), r.digest(Path(__file__)),
                               r.digest(Path(__file__).with_name("v38h_maps.py")),ids)
            ref = {k:z[k][ids] for k in ("off_map","overlap","reaches_2m","mean_error","final_error")}
        v1 = r.r0_planner(seed,path,data)
        # Restrict the vector query to polygons touching the current batch bounds.
        bounds = [p[0] if isinstance(p,tuple) else p for p in rings]
        lo = np.array([p.min(0) for p in bounds])
        hi = np.array([p.max(0) for p in bounds])
        for arm in ARMS:
            planner = r.LazyHybrid(r.V1Policy(v1),model,index,Rows(lights,ids),
                                   [routes[i] for i in ids],seed=seed)
            executor = r.mpc_hold.make("H2",maps.base,r.mpc_hold.Traffic(
                d["boxes"],d["offsets"],d["times"]),r.CONFIG)
            draws,_,_ = record(planner,ids)
            def cost(plans,pose,area,actors,mode):
                radius = np.linalg.norm(plans,axis=-1).max()+1
                use = ((lo<=pose[:,:2].max(0)+radius)&(hi>=pose[:,:2].min(0)-radius)).all(1)
                maps.rings = [rings[i] for i in np.flatnonzero(use)]
                return maps.costs(plans,pose,(arm,))[arm]
            scorer = f.bind(f.score,ARMS=("cv","ca"),penalties=cost)
            observe = scorer(draws,maps.base,traffic,np.zeros((len(ids),12),bool),d["times"])
            target = CACHE/f"{city}_{group}_{seed}_{arm}.npz"
            trace = memo(target,r.key_for(source,arm,traffic),lambda: r.run_v2(
                             planner,executor,d["poses"][:,:5],d["times"][:,:5],
                             d["boxes"],d["offsets"],on_plan=observe))
            r.require(trace.shape==(len(ids),61,6) and np.isfinite(trace).all(),"Invalid replay")
            m = r.stats(trace,d,rings)
            if arm=="MAP0":
                for k in ref:
                    np.testing.assert_allclose(m[k],ref[k],atol=.001,rtol=0)
            print(city,group,seed,arm,len(ids),m["off_map"].sum(),m["mean_error"].mean(),flush=True)
            for i,clip in enumerate(ids):
                cohort, = [k for k in ("hold","start","moving","creep") if masks[k][i]]
                rows.append([city,group,seed,traffic,arm,clip,cohort,*[m[k][i] for k in ref]])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps",type=Path,nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    rows = []
    _,key = r.audit()
    CACHE.mkdir(exist_ok=True)
    with exclusive(CACHE/"run.lock"), r.ZipFile(r.OUT/"v32_results.zip") as archive:
        for city,path in zip(CITIES,args.maps):
            rows.extend(run(city,path,archive,key))
    write("v38h_replay.csv","city group seed traffic arm clip cohort off_map overlap reaches_2m mean_error final_error",rows)


if __name__ == "__main__":
    main()
