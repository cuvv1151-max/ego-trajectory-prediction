"""V3.8g. Trace every added D3-CA departure on Singapore development logs."""
import argparse
from pathlib import Path

import numpy as np

from src.evaluation.replay import align, off_map, contacts
from v3_reports.v38_actor60 import interpolate
from src.models.bicycle import world_plan
from v3_reports import v38f_full as f
from v3_reports.v38_replay60 import (CITY, SEEDS, Rows, subset, record, scales,
                                     penalties, r, forecasts, tracks, select, compare, write)


def cases(base, alt):
    if not np.isin([base,alt],[0,1]).all():
        raise ValueError("Invalid flags")
    return np.flatnonzero(alt > base)


def policy(arm, step, fork):
    if arm == "only_ca":
        return "ca" if step == fork else "cv"
    if arm == "skip_ca":
        return "cv" if step == fork else "ca"
    return arm


def depth(points, rings):
    """Distance to polygon union for exterior points only."""
    if not len(points):
        return 0.
    starts, ends = [], []
    for ring in rings:
        for p in (ring if isinstance(ring, tuple) else (ring,)):
            starts.append(p)
            ends.append(np.roll(p,-1,axis=0))
    a = np.vstack(starts)
    v = np.vstack(ends)-a
    diff = points[:,None,:]-a
    t = np.clip((diff*v).sum(-1)/np.maximum((v*v).sum(-1),1e-20),0,1)
    return np.linalg.norm(diff-t[:,:,None]*v,axis=-1).min(1).max()


def run(seed, clip, arm, fork, planner, executor, d, area):
    draws, _, _ = record(planner, np.array([clip]))
    steps = []
    captured = []
    def observe(state, ctx, plan, tick):
        j = tick//5
        batch = draws[:, j]
        if not np.isfinite(batch).all():
            r.require(np.isnan(batch).all() and np.float32(state[0,3]) < planner.slow,"Fallback")
            steps.append((-1,-1,-1,plan[0].copy(),None))
            return plan
        past = d["times"][:, :ctx.current+1]
        ep, box, vel, speed, acc, _ = r.mpc_hold.Traffic(ctx.boxes,ctx.offsets,past).motion(tick)
        t = past[:,ctx.frames]
        models, _ = forecasts(tracks(ctx,ep),(t-t[:,-1:])[ep],box,vel,speed,acc)
        road,cars = scales(state,(ep,box,vel),"D3")
        a = penalties(batch,state[:,:3],area,(ep,box,vel),"M1")
        picks, costs = {}, {}
        for name in ("cv","ca"):
            pred = models[name]
            risk, _ = compare(state[:,:3],batch,ep,pred,pred)
            b = (a+6*risk[0].mean(2))-a
            picks[name] = int(select(batch,a,b,road,cars)["d3"][0])
            costs[name] = risk[0][0].sum(1)
        idx = picks[policy(arm,j,fork)]
        pair = [picks["cv"],picks["ca"]]
        if arm == "cv" and not captured and pair[0]!=pair[1]:
            _, rows = r.mpc.frame_rows(ctx.offsets,np.array([ctx.current]))
            captured.append((j,ctx.boxes[rows,0],state[0,:3].copy(),batch[0,pair].copy(),models,acc))
        detail = [*a[0,pair],*costs["cv"][pair],*costs["ca"][pair],
                  *batch[0,pair,-1].ravel(),cars.item()]
        steps.append((*pair,idx,batch[0,idx].copy(),detail))
        return batch[:,idx].copy()

    trace = r.run_v2(planner,executor,d["poses"][:,:5],d["times"][:,:5],
                     d["boxes"],d["offsets"],on_plan=observe)
    r.require(len(steps)==12,"Missing decisions")
    return trace,steps,captured


def attribution(d, event, clip, seed):
    j, ids, pose, plans, models, acc = event
    xy = world_plan(np.repeat(pose[None],2,axis=0),plans)
    delta = np.diff(xy,axis=1,prepend=np.broadcast_to(pose[:2],(2,1,2)))
    yaw = np.where(np.linalg.norm(delta,axis=-1)>.05,np.arctan2(delta[...,1],delta[...,0]),pose[2])
    ego = np.concatenate([xy,yaw[...,None]],axis=-1)
    def hit(box):
        return r.mpc.overlaps(ego,box,r.mpc.LENGTH,r.mpc.WIDTH)
    a,b = [hit(models[k][:,None]) for k in ("cv","ca")]
    for i,h in zip(*np.where((a!=b).any(1))):
        seconds = (h+1)*.5
        box = interpolate(d,ids[i],d["times"][0,4+5*j]+seconds)
        post = [""]*4
        if box is not None:
            logged = r.mpc.overlaps(ego[:,h],box,r.mpc.LENGTH,r.mpc.WIDTH)
            post = [*logged.astype(int),*[np.linalg.norm(models[k][i,h,:2]-box[:2]) for k in ("cv","ca")]]
        yield [clip,seed,int(ids[i]),acc[i],seconds,*a[i,:,h].astype(int),*b[i,:,h].astype(int),*post]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("map", type=Path)
    path = parser.parse_args().map
    r.torch.set_num_threads(2)
    _, key = r.audit()
    f.cv.verify(CITY,path,key,("D3",))
    f.verify(CITY,path,key,("ca",))
    data = r.load(CITY)
    layers,index = r.index_for(path,CITY)
    rings = list(layers[1].values())+layers[2]
    area = r.mpc.Drivable(rings)
    lights = r.Lights.load(r.signals(CITY),data)
    routes = r.read_routes(CITY,data)
    parents = np.unique(data["parent"])
    bounds = [p[0] if isinstance(p,tuple) else p for p in rings]
    lo,hi = np.array([p.min(0) for p in bounds]),np.array([p.max(0) for p in bounds])
    summary,frames,forks,actors = [],[],[],[]
    with r.ZipFile(r.OUT/"v32_results.zip") as archive:
        for seed in SEEDS:
            model,_ = r.read_model(archive,"attention",seed,key)
            ref = {}
            for name,folder,tag in (("cv",f.cv.OUT,"D3"),("ca",f.OUT,"ca")):
                with np.load(folder/f"{CITY}_{tag}_{seed}.npz") as z:
                    ref[name] = {k:z[k] for k in ("mean_error","final_error","off_map","overlap")}
            for clip in cases(ref["cv"]["off_map"],ref["ca"]["off_map"]):
                ids = np.array([clip])
                d = subset(data,ids)
                times = d["times"][0,4:]
                truth = d["poses"][0,4:]
                origin = truth[0,:2]
                nearby = (lo <= origin+150).all(1) & (hi >= origin-150).all(1)
                local = [rings[k] for k in np.flatnonzero(nearby)]
                logged = off_map(truth[None],rings)[0]
                drive = int(np.searchsorted(parents,data["parent"][clip]))
                fork = None
                for arm in ("cv","ca","only_ca","skip_ca"):
                    planner = r.LazyHybrid(r.V1Policy(r.r0_planner(seed,path,data)),model,index,
                                           Rows(lights,ids),[routes[clip]],seed=seed)
                    executor = r.mpc_hold.make("H2",area,r.mpc_hold.Traffic(
                        d["boxes"],d["offsets"],d["times"]),r.CONFIG)
                    trace,steps,captured = run(seed,clip,arm,fork,planner,executor,d,area)
                    m = r.stats(trace,d,rings)
                    if arm in ref:
                        for k in ref[arm]:
                            np.testing.assert_allclose(m[k][0],ref[arm][k][clip],atol=.001,rtol=0)
                    if arm == "cv":
                        fork = next(j for j,s in enumerate(steps) if s[0]!=s[1])
                        actors.extend(attribution(d,captured[0],clip,seed))
                        fork_state = trace[:,:5*fork+1]
                        event = steps[fork]
                        forks.append([clip,seed,drive,fork*.5,*event[:2],*event[4]])
                    else:
                        np.testing.assert_allclose(trace[:,:5*fork+1],fork_state,atol=1e-7,rtol=0)
                        np.testing.assert_allclose(steps[fork][4],event[4])
                        np.testing.assert_array_equal(steps[fork][:2],event[:2])
                    pose = align(trace,times[None])[0]
                    off = off_map(pose[None],rings)[0]
                    overlaps = contacts(pose[None],d["boxes"],d["offsets"])[0]
                    raster = area.outside(pose[:,:2])
                    out = np.flatnonzero(off & (np.arange(len(times))>0))
                    first = int(out[0]) if len(out) else None
                    gap = depth(pose[out,:2],local)
                    summary.append([clip,seed,arm,m["mean_error"][0],m["final_error"][0],
                                    int(m["overlap"][0]),int(logged[1:].sum()),len(out),
                                    times[first] if first else "",gap,int(raster[out].sum())])
                    for i,t in enumerate(times):
                        frames.append([clip,seed,arm,i,t,*(truth[i,:2]-origin),*(pose[i,:2]-origin),
                                       int(logged[i]),int(off[i]),int(raster[i]),int(overlaps[i])])
                    print(clip,seed,arm,summary[-1][3:],flush=True)
    r.require(len(forks)==5 and len(set(x[0] for x in forks))==5,"Unexpected case set")
    write("v38g_actors.csv","clip seed actor acceleration horizon cv_cv cv_ca ca_cv ca_ca log_cv log_ca cv_error_m ca_error_m",actors)
    write("v38g_cases.csv","clip seed arm mean_error final_error overlap logged_out frames_out first_out_s max_depth_m raster_agree_out",summary)
    write("v38g_forks.csv","clip seed drive fork_s cv_idx ca_idx map_cv map_ca cv_hits_cv cv_hits_ca ca_hits_cv ca_hits_ca cv_x cv_y ca_x ca_y scale",forks)
    write("v38g_frames.csv","clip seed arm frame time log_x log_y x y logged_out outside raster_out overlap",frames)


if __name__ == "__main__":
    main()
