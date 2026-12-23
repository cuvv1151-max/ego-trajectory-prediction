"""V3.8h development-only map costs and matched initial-decision screen."""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.evaluation.replay import off_map
from src.models.bicycle import world_plan, CENTER, LENGTH, WIDTH
from v3_reports.v38_motion import CITIES, SEEDS, OUT, inputs, select, write, r
from v3.status import ROOT

ARMS = tuple(f"MAP{i}" for i in range(5))


def envelope(xy, pose):
    delta = np.diff(xy, axis=2, prepend=np.broadcast_to(pose[:,None,None,:2], xy[:,:,:1].shape))
    yaw = np.where(np.linalg.norm(delta,axis=-1)>.05,
                   np.arctan2(delta[...,1],delta[...,0]),pose[:,None,None,2])
    u = np.stack([np.cos(yaw),np.sin(yaw)],-1)
    v = np.stack([-u[...,1],u[...,0]],-1)
    for i,j in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        yield xy + (CENTER+i*(LENGTH/2+.2))*u + j*(WIDTH/2+.2)*v


class Maps:
    def __init__(self, rings):
        self.rings = rings
        self.base = r.mpc.Drivable(rings)
        self.fine = r.mpc.Drivable(rings, resolution=.25)

    def costs(self, batch, pose, arms=ARMS):
        n,k = batch.shape[:2]
        xy = world_plan(np.repeat(pose,k,0),batch.reshape(-1,6,2)).reshape(n,k,6,2)
        result = {}
        if "MAP0" in arms:
            result["MAP0"] = 4*self.base.outside(xy).mean(2)
        if "MAP1" in arms:
            result["MAP1"] = 4*self.fine.outside(xy).mean(2)
        if not set(arms).intersection(ARMS[2:]):
            return result
        outside = off_map(xy.reshape(-1,6,2),self.rings).reshape(n,k,6)
        exact = 4*outside.mean(2)
        if "MAP2" in arms:
            result["MAP2"] = exact
        if "MAP3" in arms:
            # Sample a clearance band around the rear point on the finer grid.
            proximity = np.zeros_like(outside,dtype=float)
            for radius in (.75,.5,.25):
                near = np.zeros_like(outside)
                for angle in np.arange(8)*np.pi/4:
                    near |= self.fine.outside(xy+radius*np.array([np.cos(angle),np.sin(angle)]))
                proximity += near/3
            result["MAP3"] = exact + np.where(outside,1.,proximity).mean(2)
        if "MAP4" in arms:
            fraction = sum(self.fine.outside(p).astype(float) for p in envelope(xy,pose))/8
            result["MAP4"] = exact + fraction.mean(2)
        return result


def pilots():
    with (ROOT/"results/v38g_forks.csv").open() as stream:
        return {int(x["clip"]):int(x["seed"]) for x in csv.DictReader(stream)}


def screen(city,path):
    r.check_map(path,city)
    d = r.load(city)
    ids, truth, _ = inputs(city,d)
    layers,_ = r.index_for(path,city)
    maps = Maps(list(layers[1].values())+layers[2])
    keep = ~np.isin(ids,list(pilots()) if city=="singapore" else [])
    rows = []
    for seed in SEEDS:
        with np.load(OUT/f"{city}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"],d["T"])
            np.testing.assert_array_equal(z["ids"],ids)
            draws,a,b,road,cars = (z[k] for k in ("draws","map_cost","traffic_cost","road","cars"))
        costs = maps.costs(draws,d["poses"][ids,4,:3])
        np.testing.assert_array_equal(costs["MAP0"],a)
        picks = {name:select(draws,c,b,road,cars)["d3"] for name,c in costs.items()}
        ade = np.linalg.norm(draws-truth[ids,None],axis=-1).mean(2)
        i = np.flatnonzero(keep)
        old = picks["MAP0"][i]
        flag = costs["MAP2"] > 0
        for name in ARMS:
            chosen = picks[name][i]
            diff = ade[i,chosen]-ade[i,old]
            rows.append([city,seed,name,len(i),int((old!=chosen).sum()),ade[i,chosen].mean(),
                         diff.mean(),flag[i,chosen].sum(),(b[i,chosen]>0).sum(),
                         (flag[i,old]&~flag[i,chosen]).sum(),(~flag[i,old]&flag[i,chosen]).sum()])
        print(city,seed,len(i),"screened",flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps",type=Path,nargs=2)
    args = parser.parse_args()
    r.torch.set_num_threads(2)
    rows = []
    for city,path in zip(CITIES,args.maps):
        rows.extend(screen(city,path))
    write("v38h_screen.csv","city seed arm decisions changed ade delta vector_out forecast_hit removed added",rows)


if __name__ == "__main__":
    main()
