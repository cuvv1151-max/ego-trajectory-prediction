"""Clip 1222: H2 cost decomposition and rerun with one offset intervention."""
import json
import sys
from unittest.mock import patch
import numpy as np
import torch
from src.models import mpc
from v3_reports import v38j_pilot as pilot


def breakdown(control, state, plan, tick, row):
    action = mpc.pursuit(state, plan, (tick % 5)*mpc.DT)[:,None] + control.offsets[None]
    roll = mpc.rollout(state, action)
    cost = control.costs(state, plan, tick, roll)
    map_hits = control.drivable.outside(roll[row:row+1,...,:2])[0]
    contact_hits = control.contacts(state, roll, tick, control.traffic.motion(tick))[row]
    road = control.map*(map_hits*mpc.DISCOUNT).sum(1)
    traffic = control.contact*(contact_hits*mpc.DISCOUNT).sum(1)
    total = cost[row]+traffic
    pick = int(total.argmin())
    if pick != control.choices[-1][row]:
        raise ValueError("Reconstructed winner differs")
    def diff(values):
        return float(values[23]-values[22])
    return dict(winner=pick, total_23_minus_22=diff(total), tracking_comfort=diff(cost[row]-road),
                map_term=diff(road), contact_term=diff(traffic),
                map_steps=[(np.flatnonzero(map_hits[k])+1).tolist() for k in (22,23)],
                contact_steps=[(np.flatnonzero(contact_hits[k])+1).tolist() for k in (22,23)])


def replay(data, arm, device, row, force=None):
    cls = pilot.r.mpc_hold.HoldMPC
    original = cls.__call__
    info = {}
    def observe(self, state, plan, tick):
        action = original(self,state,plan,tick)
        if tick == 43:
            info.update(breakdown(self,state,plan,tick,row))
            if force is not None:
                action[row] = mpc.pursuit(state,plan,3*mpc.DT)[row]+self.offsets[force]
        return action
    with patch.object(cls, "__call__", observe):
        pair = pilot.run(data,device,arm)
    return pair, info


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = pilot.load()
    row = np.flatnonzero(data[0]["ids"]==1222).item()
    for arm in pilot.ARMS:
        cpu, a = replay(data,arm,"cpu",row)
        print(arm, "cpu", json.dumps(a), flush=True)
        if "--cpu-only" in sys.argv:
            continue
        gpu, b = replay(data,arm,"cuda",row)
        print(arm, "cuda", json.dumps(b), flush=True)
        fixed, c = replay(data,arm,"cuda",row,a["winner"])
        np.testing.assert_array_equal(gpu[0][:,:44],fixed[0][:,:44])
        if b != c:
            raise ValueError("CUDA control not reproducible")
        for name, pair in (("original",gpu),("forced43",fixed)):
            err = np.linalg.norm(cpu[0][row,:,:2]-pair[0][row,:,:2],axis=-1)*1000
            print(arm,name,json.dumps(dict(peak_mm=err.max(),tick44_mm=err[44],
                  endpoint_mm=err[-1],batch=pilot.compare(cpu,pair))),flush=True)

