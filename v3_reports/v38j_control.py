"""Trace H2 decisions for clip 1222 in the original 64-row V3.8j batch."""
import json
import sys
from unittest.mock import patch
import numpy as np
import torch
from src.models.bicycle import step
from v3_reports import v38j_pilot as pilot


def capture(inputs, arm, device, row):
    cls = pilot.r.mpc_hold.HoldMPC
    original = cls.__call__
    history = []

    def observe(self, state, plan, tick):
        action = original(self, state, plan, tick)
        assert tick == len(history)
        choice = int(self.choices[-1][row])
        history.append((choice, action[row].copy(), self.offsets[choice].copy(), plan[row].copy()))
        return action

    with patch.object(cls, "__call__", observe):
        result = pilot.run(inputs, device, arm)
    if len(history) != 60:
        raise ValueError("Incomplete controller history")
    return result, history


def compare(cpu, gpu, row):
    a, b = cpu[0][0][row], gpu[0][0][row]
    gap = np.linalg.norm(a[:,:2]-b[:,:2], axis=1)*1000
    for tick, (left, right) in enumerate(zip(cpu[1], gpu[1], strict=True)):
        i, u, offset, plan = left
        j, v, other, alt = right
        if tick not in (40, 42, 43, 44, 45) and i == j and np.max(np.abs(u-v)) < .01:
            continue
        # Hold CUDA state and pursuit fixed, replace only the discrete offset.
        swapped = step(b[tick:tick+1], (v-other+offset)[None])[0]
        yield dict(tick=tick, h2=[i,j], before_mm=round(gap[tick],6),
                   after_mm=round(gap[tick+1],6),
                   swapped_mm=round(float(np.linalg.norm(swapped[:2]-a[tick+1,:2])*1000),6),
                   plan_max_mm=round(float(np.linalg.norm(plan-alt,axis=1).max()*1000),6),
                   cpu_u=u.round(7).tolist(), cuda_u=v.round(7).tolist())


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = pilot.load()
    row = np.flatnonzero(data[0]["ids"] == 1222).item()
    for arm in pilot.ARMS:
        cpu = capture(data, arm, "cpu", row)
        if "--cpu-only" in sys.argv:
            assert all(x["swapped_mm"] < .001 for x in compare(cpu, cpu, row))
            print(arm, "CPU self-check passed")
            continue
        gpu = capture(data, arm, "cuda", row)
        print(arm, json.dumps(pilot.compare(cpu[0], gpu[0])), flush=True)
        for event in compare(cpu, gpu, row):
            print(json.dumps(event), flush=True)
