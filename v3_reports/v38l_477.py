"""V3.8L. Clip 477 one-tick interventions within the original pilot batch."""
import csv
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from src.evaluation.replay import align, contacts
from v3_reports.v38k_margin import gaps, near_cost, mpc, mpc_hold, pilot


def use_k3(rule, tick, first):
    if rule not in ("k0", "k3", "only", "except"):
        raise ValueError(rule)
    return rule == "k3" or (rule == "only" and tick == first) or (
        rule == "except" and tick != first)


def replay(data, arm, row, rule, first=None):
    history = []
    d = data[0]

    def control(ctrl, state, plan, tick):
        if tick != len(history):
            raise ValueError("Unexpected tick")
        cmds = mpc.pursuit(state, plan, tick%5*mpc.DT)[:,None] + ctrl.offsets[None]
        roll = mpc.rollout(state, cmds)
        rows = ctrl.traffic.motion(tick)
        hit = ctrl.contacts(state, roll, tick, rows)
        hard = ctrl.costs(state, plan, tick, roll) + ctrl.contact*(hit*mpc.DISCOUNT).sum(2)
        # Preserve K3 batch context for both interventions. Only 477 switches.
        k3 = np.full(len(state), rule != "k0")
        k3[row] = use_k3(rule, tick, first)
        gap = gaps(ctrl, state, roll, rows)
        np.testing.assert_array_equal(gap <= 0, hit)
        soft = hard + near_cost(gap)
        pick = np.where(k3, soft.argmin(1), hard.argmin(1))
        ctrl.choices.append(pick)
        i, j = hard[row].argmin(), soft[row].argmin()
        history.append([arm, rule, tick, int(pick[row]), i, j,
                        hard[row,j]-hard[row,i], soft[row,j]-soft[row,i]])
        return cmds[np.arange(len(state)), pick]

    with patch.object(mpc_hold.HoldMPC, "__call__", control):
        trace, choices, metrics, _ = pilot.run(data, "cpu", arm)
    pose = align(trace, d["times"][:,4:])
    hit = contacts(pose, d["boxes"], d["offsets"])[row]
    if len(history) != 60 or bool(metrics["overlap"][row]) != hit[1:].any():
        raise ValueError("Trace mismatch")
    errors = np.linalg.norm(pose[row,:,:2]-d["poses"][row,4:,:2], axis=1)
    for t, line in enumerate(history):
        line.extend([choices[row,t//5], int(hit[t+1]), errors[t+1]])
    return history, [arm, rule, *[float(metrics[m][row]) for m in pilot.METRICS],
                     int(hit[1:].sum())]


def first_change(left, right):
    if len(left) != len(right):
        raise ValueError("Unequal histories")
    return next(i for i,(a,b) in enumerate(zip(left,right)) if a[3]!=b[3])


def main(out, reference):
    torch.set_num_threads(2)
    data = pilot.load()
    row = np.flatnonzero(data[0]["ids"] == 477).item()
    with reference.open() as f:
        refs = {x["arm"]:x for x in csv.DictReader(f) if x["clip"]=="477"}
    ticks, summary = [], []
    for arm in pilot.ARMS:
        runs = {}
        first = None
        for rule in ("k0","k3","only","except"):
            hist, stats = replay(data, arm, row, rule, first)
            runs[rule] = hist
            if rule in ("k0","k3"):
                expected = [float(refs[arm][rule+"_"+m]) for m in pilot.METRICS]
                np.testing.assert_allclose(stats[2:-1], expected, rtol=0, atol=1e-5)
            if rule == "k3":
                first = first_change(runs["k0"], hist)
                n = sum(a[3]!=b[3] for a,b in zip(runs["k0"],hist))
                if n != int(refs[arm]["changed_ticks"]):
                    raise ValueError("Control count mismatch")
            if rule in ("only","except"):
                target = runs["k3" if rule=="only" else "k0"]
                if [x[3] for x in hist[:first+1]] != [x[3] for x in target[:first+1]]:
                    raise ValueError("Intervention mismatch")
            ticks.extend(hist)
            summary.append(stats)
            print(stats, first, flush=True)
    for name, fields, rows in (
        ("ticks","arm rule tick applied hard_pick soft_pick hard_delta soft_delta plan_id next_frame_overlap next_frame_error_m",ticks),
        ("summary","arm rule "+" ".join(pilot.METRICS)+" overlap_frames",summary)):
        with (out/("v38l_"+name+".csv")).open("w",newline="") as f:
            writer = csv.writer(f,lineterminator="\n")
            writer.writerow(fields.split())
            writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[1])/"v38k_paired.csv")
