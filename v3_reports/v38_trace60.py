"""Singapore development clip 60. Matched first-choice interventions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.models.bicycle import world_plan
from src.evaluation.replay import align, contacts, off_map
from v3_reports.v34_trace import record, subset, Rows
from v3_reports.v34_rank import penalties, observed_traffic, rerank
from v3_reports.v34_full_report import write
from v3_reports.v37_adaptive import ARMS, SEEDS, ROOT, OUT, full, r, verify, score, scales
from v3_reports.v38_draws import OUT as CACHE

CLIP = 60
CITY = "singapore"


def rule(arm, tick):
    return {"M2": "M2", "D3": "D3", "first_D3": "M2" if tick else "D3",
            "first_M2": "D3" if tick else "M2"}[arm]


def local(points, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return (points - pose[:2]) @ np.array([[c, -s], [s, c]])


def record_actors(state, ctx, traffic, batch, choices, seed, area):
    ep, boxes, vel = traffic
    _, indices = r.mpc.frame_rows(ctx.offsets, np.array([ctx.current]))
    np.testing.assert_array_equal(ctx.boxes[indices, 1:6], boxes)
    actor_ids = ctx.boxes[indices, 0].astype(int)
    pos = local(boxes[:, :2], state[0])
    speed = local(vel, np.array([0., 0., state[0, 2]]))
    weights = [scales(state, (ep[i:i+1],boxes[i:i+1],vel[i:i+1]), "D3")[1].item()
               for i in range(len(ep))]
    j = list(dict.fromkeys(choices))
    plans = batch[0, j]
    xy = world_plan(np.repeat(state[:, :3], len(j), axis=0), plans)
    delta = np.diff(xy, axis=1, prepend=np.broadcast_to(state[0,:2], (len(j),1,2)))
    yaw = np.where(np.linalg.norm(delta, axis=-1) > .05,
                   np.arctan2(delta[...,1], delta[...,0]), state[0,2])
    ego = np.concatenate([xy,yaw[...,None]], axis=-1)
    actors = np.repeat(boxes[:,None,:].astype(float), 6, axis=1)
    actors[:,:,:2] += vel[:,None,:] * (.5*np.arange(1,7))[None,:,None]
    hit = r.mpc.overlaps(ego[None], actors[:,None], r.mpc.LENGTH, r.mpc.WIDTH)
    map_cost = penalties(batch, state[:,:3], area, traffic, "M1")
    fixed = penalties(batch, state[:,:3], area, traffic, "M2")
    np.testing.assert_allclose(hit.any(0).sum(1), (fixed-map_cost)[0,j])
    for i, actor in enumerate(actor_ids):
        if not hit[i].any() and weights[i] < max(weights):
            continue
        for k, idx in enumerate(j):
            yield [seed, idx, actor, *pos[i], *speed[i], weights[i],
                   int(weights[i] == max(weights)), *hit[i,k].astype(int)]


def replay(seed, arm, planner, executor, d, rings, area, cache, actors):
    draws, _, _ = record(planner, np.array([CLIP]))
    changes = np.zeros((1,12),bool)
    policies = dict(M2=rerank(draws, area, "M2", changes, d["times"]),
                    D3=score(draws, area, "D3", changes, d["times"]))
    plans = []

    def observe(state, ctx, plan, tick):
        policy = rule(arm,tick)
        batch = draws[:, tick//5]
        if not np.isfinite(batch).all():
            r.require(np.isnan(batch).all() and state[0,3].astype(np.float32) < planner.slow,
                      "Unexpected fallback")
            plans.append([seed,arm,tick/10,policy,state[0,3],-1,-1,-1,"","",*plan[0,-1]])
            return plan
        if tick == 0:
            np.testing.assert_allclose(batch[0],cache,atol=1e-3,rtol=0)
        traffic = observed_traffic(ctx,d["times"])
        p = r.torch.from_numpy(batch)
        gaps = r.torch.linalg.norm(p[:,:,None]-p[:,None],dim=-1).mean(-1).mean(2).numpy()
        m2 = penalties(batch,state[:,:3],area,traffic,"M2")
        a = penalties(batch,state[:,:3],area,traffic,"M1")
        road, cars = scales(state,traffic,"D3")
        d3 = m2+(road-1)*a+(cars-1)*(m2-a)
        picks = dict(M2=int((gaps+m2).argmin()),D3=int((gaps+d3).argmin()))
        idx = picks[policy]
        result = policies[policy](state,ctx,plan,tick)
        np.testing.assert_array_equal(result[0],batch[0,idx])
        if tick == 0 and arm == "M2":
            actors.extend(record_actors(state,ctx,traffic,batch,picks.values(),seed,area))
        plans.append([seed,arm,tick/10,policy,state[0,3],picks["M2"],picks["D3"],idx,
                      road.item(),cars.item(),*result[0,-1]])
        return result

    trace = r.run_v2(planner,executor,d["poses"][:,:5],d["times"][:,:5],
                     d["boxes"],d["offsets"],on_plan=observe)
    metrics = r.stats(trace,d,rings)
    times = d["times"][:,4:]
    pose = align(trace,times)
    origin = d["poses"][0,4]
    ref = local(d["poses"][0,4:,:2],origin)
    actual = local(pose[0,:,:2],origin)
    hit = contacts(pose,d["boxes"],d["offsets"])[0]
    off = off_map(pose,rings)[0]
    err = np.linalg.norm(ref-actual,axis=1)
    frames = [[seed,arm,i,t,*ref[i],*actual[i],err[i],int(hit[i]),int(off[i])]
              for i,t in enumerate(times[0])]
    return metrics,plans,frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map", type=Path)
    path = parser.parse_args().map
    r.torch.set_num_threads(2)
    _, key = r.audit()
    verify(CITY,path,key,ARMS)
    data = r.load(CITY)
    ids = np.array([CLIP])
    d = subset(data,ids)
    layers,index = r.index_for(path,CITY)
    rings = list(layers[1].values())+layers[2]
    area = r.mpc.Drivable(rings)
    lights = Rows(r.Lights.load(r.signals(CITY),data),ids)
    routes = [r.read_routes(CITY,data)[CLIP]]
    with (ROOT/"results/v38b_case60.csv").open() as f:
        expected = {(int(x["seed"]),x["method"]): int(x["index"]) for x in csv.DictReader(f)}
    stats, plans, frames, actors = [], [], [], []
    with r.ZipFile(r.OUT/"v32_results.zip") as archive:
        for seed in SEEDS:
            model,_ = r.read_model(archive,"attention",seed,key)
            with np.load(CACHE/f"{CITY}_{seed}.npz") as z:
                np.testing.assert_array_equal(z["T"],data["T"])
                row, = np.flatnonzero(z["ids"] == CLIP)
                cache = z["draws"][row]
            if seed == 17:
                from v3_reports.v38_actor60 import diagnose
                diagnose(d, cache, area)
            for arm in ("M2","D3","first_D3","first_M2"):
                planner = r.LazyHybrid(r.V1Policy(r.r0_planner(seed,path,data)),model,index,lights,routes,seed=seed)
                executor = r.mpc_hold.make("H2",area,r.mpc_hold.Traffic(
                    d["boxes"],d["offsets"],d["times"]),r.CONFIG)
                m, steps, trajectory = replay(seed,arm,planner,executor,d,rings,area,cache,actors)
                r.require(len(steps)==12 and steps[0][7]==expected[seed,rule(arm,0).lower()],
                          "Initial choice mismatch")
                drift = ""
                if arm in ("M2","D3"):
                    folder = full.OUT if arm=="M2" else OUT
                    with np.load(folder/f"{CITY}_{arm}_{seed}.npz") as z:
                        drift = float(m["mean_error"][0]-z["mean_error"][CLIP])
                        print(seed,arm,"mean_error",m["mean_error"][0],"drift",drift,flush=True)
                        for k in ("mean_error","final_error","overlap","off_map"):
                            np.testing.assert_allclose(m[k][0],z[k][CLIP],atol=.001,rtol=0)
                stats.append([seed,arm,*[m[k][0] for k in ("mean_error","final_error","distance","overlap","off_map")],drift])
                plans.extend(steps)
                frames.extend(trajectory)
    write("v38c_summary.csv","seed arm mean_error final_error distance overlap off_map mean_drift",stats)
    write("v38c_plans.csv","seed arm seconds policy speed m2_idx d3_idx chosen d3_map_scale d3_traffic_scale end_x end_y",plans)
    write("v38c_frames.csv","seed arm frame seconds log_x log_y ego_x ego_y error overlap off_map",frames)
    write("v38c_actors.csv","seed candidate actor x y vx vy scale maximum hit05 hit10 hit15 hit20 hit25 hit30",actors)
    print("Exported",len(stats),"runs",len(plans),"decisions",len(frames),"frames")


if __name__ == "__main__":
    main()

