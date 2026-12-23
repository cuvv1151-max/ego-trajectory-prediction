"""V3.8k diagnostic only. Run in a fresh V3.8j pilot extraction."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from src.models import mpc, mpc_hold
from v3_reports import v38j_pilot as pilot

BAND = .25
WEIGHT = 10.


def separation(ego, actors, length, width):
    """Largest signed SAT gap (metres), not Euclidean corner distance."""
    c, s = np.cos(ego[..., 2]), np.sin(ego[..., 2])
    dx = actors[..., 0]-ego[..., 0]-mpc.CENTER*c
    dy = actors[..., 1]-ego[..., 1]-mpc.CENTER*s
    u, v = c*dx+s*dy, c*dy-s*dx
    h = actors[..., 2]-ego[..., 2]
    a, b = np.cos(h), np.sin(h)
    l, w = actors[..., 3]/2, actors[..., 4]/2
    return np.maximum.reduce([
        abs(u)-(length/2+l*abs(a)+w*abs(b)),
        abs(v)-(width/2+l*abs(b)+w*abs(a)),
        abs(u*a+v*b)-(l+length/2*abs(a)+width/2*abs(b)),
        abs(v*a-u*b)-(w+length/2*abs(b)+width/2*abs(a))])


def near_cost(gap):
    return WEIGHT*(np.clip(1-gap/BAND, 0, 1)**2 * mpc.DISCOUNT).sum(-1)


def gaps(ctrl, state, roll, rows):
    if ctrl.prediction != "cv" or not ctrl.skip_faster:
        raise ValueError("H2 only")
    ep, box, vel = rows[:3]
    out = np.full(roll.shape[:-1], np.inf)
    c, s = np.cos(state[ep,2]), np.sin(state[ep,2])
    u = (box[:,0]-state[ep,0]-mpc.CENTER*c)*c + (box[:,1]-state[ep,1]-mpc.CENTER*s)*s
    keep = ~((u > 0) & (vel[:,0]*c+vel[:,1]*s >= state[ep,3]))
    t = mpc.HORIZON*mpc.DT
    reach = (state[ep,3]*t + .5*mpc.MAX_ACCEL*t*t + np.linalg.norm(vel,axis=1)*t
             + np.hypot(mpc.LENGTH/2+mpc.CENTER,mpc.WIDTH/2)
             + 1.5*ctrl.margin + np.hypot(box[:,3],box[:,4])/2)
    keep &= np.linalg.norm(box[:,:2]-state[ep,:2],axis=1) <= reach
    ix = np.flatnonzero(keep)
    for start in range(0,len(ix),256):
        p = ix[start:start+256]
        actors = np.repeat(box[p,None,:].astype(float),mpc.HORIZON,axis=1)
        actors[:,:,:2] += vel[p,None,:]*(mpc.DT*np.arange(1,mpc.HORIZON+1))[None,:,None]
        g = separation(roll[ep[p]], actors[:,None], mpc.LENGTH+2*ctrl.margin, mpc.WIDTH+2*ctrl.margin)
        np.minimum.at(out,ep[p],g)
    return out


def probe(ctrl, state, plan, rows, row, arm, winner):
    """Shift all observed boxes of one clip by a common map-axis translation."""
    mask = rows[0]==row
    sub = (np.zeros(mask.sum(),int), *(a[mask] for a in rows[1:]))
    state, plan = state[[row]], plan[[row]]
    base = mpc.pursuit(state,plan,3*mpc.DT)
    roll = mpc.rollout(state,base[:,None]+ctrl.offsets[None])
    fixed = ctrl.costs(state,plan,43,roll)[0]
    for axis in (0,1):
        for mm in (0, -.001,.001,-.01,.01,-.1,.1,-1.,1.,-10.,10.):
            if axis and not mm:
                continue
            box = sub[1].copy()
            box[:,axis] += mm/1000
            moved = (sub[0],box,*sub[2:])
            g = gaps(ctrl,state,roll,moved)[0]
            hit = ctrl.contacts(state,roll,43,moved)[0]
            np.testing.assert_array_equal(g<=0,hit)
            hard = fixed + ctrl.contact*(hit*mpc.DISCOUNT).sum(1)
            soft = hard + near_cost(g)
            if not mm and hard.argmin()!=winner:
                raise ValueError("K0 control drift")
            yield [arm,"xy"[axis],mm,g[22,7]*1000,g[23,7]*1000,
                   hard.argmin(),soft.argmin(),hard[23]-hard[22],soft[23]-soft[22]]


def evaluate(inputs, arm, row, probes):
    cls = mpc_hold.HoldMPC
    original = cls.__call__
    actions = []

    def baseline(ctrl,state,plan,tick):
        output = original(ctrl,state,plan,tick)
        actions.append(ctrl.choices[-1].copy())
        if tick==43:
            probes.extend(probe(ctrl,state,plan,ctrl.traffic.motion(tick),row,arm,actions[-1][row]))
        return output

    revised = []
    def candidate(ctrl,state,plan,tick):
        commands = mpc.pursuit(state,plan,(tick%5)*mpc.DT)[:,None]+ctrl.offsets[None]
        roll = mpc.rollout(state,commands)
        rows = ctrl.traffic.motion(tick)
        g = gaps(ctrl,state,roll,rows)
        hit = ctrl.contacts(state,roll,tick,rows)
        np.testing.assert_array_equal(g<=0,hit)
        cost = ctrl.costs(state,plan,tick,roll)
        cost += ctrl.contact*(hit*mpc.DISCOUNT).sum(2)
        pick = (cost+near_cost(g)).argmin(1)
        ctrl.choices.append(pick)
        revised.append(pick)
        return commands[np.arange(len(state)),pick]

    with patch.object(cls,"__call__",baseline):
        a = pilot.run(inputs,"cpu",arm)
    with patch.object(cls,"__call__",candidate):
        b = pilot.run(inputs,"cpu",arm)
    if len(actions)!=60 or len(revised)!=60:
        raise ValueError("Incomplete rollout")
    d = inputs[0]
    for flag in pilot.FLAGS:
        np.testing.assert_array_equal(a[2][flag],d[arm+flag])
    for j,clip in enumerate(d["ids"]):
        yield [arm,int(clip),int((np.array(actions)[:,j]!=np.array(revised)[:,j]).sum()),
               actions[43][j],revised[43][j],
               *[run[2][metric][j] for metric in pilot.METRICS for run in (a,b)]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    inputs = pilot.load()
    row = np.flatnonzero(inputs[0]["ids"]==1222).item()
    probes, results = [], []
    for arm in pilot.ARMS:
        results.extend(evaluate(inputs,arm,row,probes))
        print(arm,"verified",flush=True)
    for name,header,rows in (
        ("probe","arm axis shift_mm gap22_mm gap23_mm k0 k3 delta_k0 delta_k3",probes),
        ("paired","arm clip changed_ticks k0_43 k3_43 "+" ".join(
            k+"_"+m for m in pilot.METRICS for k in ("k0","k3")),results)):
        with (args.output/f"v38k_{name}.csv").open("w",newline="") as stream:
            w = csv.writer(stream,lineterminator="\n")
            w.writerow(header.split())
            w.writerows(rows)


if __name__ == "__main__":
    main()
