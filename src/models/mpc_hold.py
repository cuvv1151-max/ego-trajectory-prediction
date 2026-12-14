"""Round 8 MPC candidates: the round 7 MPC with a hold rule (docs/round8_plan.md).

H0 predicts other vehicles at constant velocity, H1 at constant acceleration along their
direction of travel, and H2 is H0 without vehicles ahead that move at least as fast as the
ego vehicle along its heading. All three forbid positive acceleration offsets while the
current plan's last waypoint lies within STOP metres of the ego position.
"""
import numpy as np

from src.models import mpc
from src.models.bicycle import CENTER, DT, LENGTH, WIDTH, pursuit

STOP = 1.
ACCEL = (-4., 3.)
CANDIDATES = {"H0": dict(prediction="cv", skip_faster=False), "H1": dict(prediction="ca", skip_faster=False),
              "H2": dict(prediction="cv", skip_faster=True)}


class Traffic(mpc.Traffic):
    """Adds the observation about 0.5 s before the earlier one, for an acceleration estimate."""

    def earlier(self, frame_time):
        return (self.times <= (frame_time-.5+1e-3)[:, None]).sum(1)-1

    def motion(self, tick):
        """Rows of vehicles at a tick with position, heading, speed now, acceleration and direction."""
        n = len(self.times)
        now = self.times[:, 4+tick]
        e1 = self.earlier(now)
        t1 = self.times[np.arange(n), e1]
        e2 = self.earlier(t1)
        t2 = self.times[np.arange(n), np.maximum(e2, 0)]
        ep, rows = mpc.frame_rows(self.offsets, np.full(n, 4+tick))
        box = self.boxes[rows]
        key = ep.astype(np.int64)*10**7 + box[:, 0].astype(np.int64)

        def lookup(frames):
            pep, prows = mpc.frame_rows(self.offsets, np.maximum(frames, 0))
            pkey = pep.astype(np.int64)*10**7 + self.boxes[prows, 0].astype(np.int64)
            pos = np.full((len(key), 2), np.nan)
            if len(pkey) and len(key):
                order = np.argsort(pkey)
                idx = np.minimum(np.searchsorted(pkey[order], key), len(order)-1)
                found = (pkey[order][idx] == key) & (frames[ep] >= 0)
                pos[found] = self.boxes[prows[order[idx[found]]], 1:3]
            return pos

        p1, p2 = lookup(e1), lookup(e2)
        dt1, dt2 = (now-t1)[ep], (t1-t2)[ep]
        vel = np.where(np.isnan(p1), 0., (box[:, 1:3]-p1)/dt1[:, None])
        v_prev = (p1-p2)/np.where(dt2 > 0, dt2, np.inf)[:, None]
        s1 = np.linalg.norm(vel, axis=1)
        s0 = np.linalg.norm(np.nan_to_num(v_prev), axis=1)
        has2 = ~np.isnan(p2).any(1) & ~np.isnan(p1).any(1) & (e2[ep] >= 0)
        gap = (dt1+dt2)/2
        acc = np.where(has2, np.clip((s1-s0)/np.where(gap > 0, gap, np.inf), *ACCEL), 0.)
        s_now = np.maximum(0., s1 + acc*dt1/2)
        heading = np.column_stack([np.cos(box[:, 3]), np.sin(box[:, 3])])
        direction = np.where((s1 > .5)[:, None], vel/np.maximum(s1, 1e-9)[:, None], heading)
        return ep, box[:, 1:6], vel, s_now, acc, direction


def travel(s_now, acc, t):
    """Distance covered at constant acceleration with speed floored at zero, for times t."""
    stop = np.where(acc < 0, s_now/np.maximum(-acc, 1e-9), np.inf)
    tt = np.minimum(t[None, :], stop[:, None])
    return s_now[:, None]*tt + .5*acc[:, None]*tt**2


class HoldMPC(mpc.MPC):
    def __init__(self, drivable, traffic, contact, map, margin, prediction="cv", skip_faster=False, stop=STOP,
                 offsets=None):
        super().__init__(drivable, traffic, contact, map, margin, offsets)
        assert prediction in ("cv", "ca")
        self.prediction, self.skip_faster, self.stop = prediction, skip_faster, stop

    def costs(self, state, plan, tick, roll):
        cost = super().costs(state, plan, tick, roll)
        stop = np.linalg.norm(plan[:, -1]-state[:, :2], axis=1) < self.stop
        cost[np.ix_(stop, self.offsets[:, 0] > 0)] = np.inf
        return cost

    def contacts(self, state, roll, tick, rows):
        n, k = roll.shape[:2]
        hit = np.zeros((n, k, mpc.HORIZON), bool)
        ep, box, vel, s_now, acc, direction = rows
        if not len(ep):
            return hit
        if self.skip_faster:
            c, s = np.cos(state[ep, 2]), np.sin(state[ep, 2])
            u = (box[:, 0]-state[ep, 0]-CENTER*c)*c + (box[:, 1]-state[ep, 1]-CENTER*s)*s
            keep = ~((u > 0) & (vel[:, 0]*c+vel[:, 1]*s >= state[ep, 3]))
            ep, box, vel, s_now, acc, direction = (x[keep] for x in (ep, box, vel, s_now, acc, direction))
        t = mpc.HORIZON*DT
        speed = np.linalg.norm(vel, axis=1) if self.prediction == "cv" else s_now + np.maximum(acc, 0)*t
        reach = (state[ep, 3]*t + .5*mpc.MAX_ACCEL*t*t + speed*t + np.hypot(LENGTH/2+CENTER, WIDTH/2)
                 + 1.5*self.margin + np.hypot(box[:, 3], box[:, 4])/2)
        near = np.linalg.norm(box[:, :2]-state[ep, :2], axis=1) <= reach
        ep, box, vel, s_now, acc, direction = (x[near] for x in (ep, box, vel, s_now, acc, direction))
        times = DT*np.arange(1, mpc.HORIZON+1)
        length, width = LENGTH+2*self.margin, WIDTH+2*self.margin
        for part in np.array_split(np.arange(len(ep)), max(1, -(-len(ep)//mpc.CHUNK))):
            if not len(part):
                continue
            if self.prediction == "cv":
                centre = box[part, None, :2] + vel[part, None, :]*times[None, :, None]
            else:
                centre = box[part, None, :2] + direction[part, None, :]*travel(s_now[part], acc[part], times)[:, :, None]
            actors = np.concatenate([centre, np.broadcast_to(box[part, None, 2:], (len(part), mpc.HORIZON, 3))], 2)
            yes = mpc.overlaps(roll[ep[part]], actors[:, None], length, width)
            np.logical_or.at(hit, ep[part], yes)
        return hit

    def __call__(self, state, plan, tick):
        base = pursuit(state, plan, (tick % 5)*DT)
        command = base[:, None, :] + self.offsets[None]
        n = len(state)
        best = np.zeros(n, int)
        if len(self.offsets) > 1 or self.offsets.any():
            traffic = self.traffic.motion(tick) if self.contact else None
            for idx in np.array_split(np.arange(n), max(1, -(-n//mpc.EPISODES))):
                roll = mpc.rollout(state[idx], command[idx])
                cost = self.costs(state[idx], plan[idx], tick, roll)
                if self.contact:
                    mine = (traffic[0] >= idx[0]) & (traffic[0] <= idx[-1])
                    rows = (traffic[0][mine]-idx[0], *(x[mine] for x in traffic[1:]))
                    cost += self.contact*(self.contacts(state[idx], roll, tick, rows)*mpc.DISCOUNT).sum(2)
                best[idx] = cost.argmin(1)
        self.choices.append(best)
        return command[np.arange(n), best]


def make(name, drivable, traffic, config):
    return HoldMPC(drivable, traffic, config["contact"], config["map"], config["margin"], **CANDIDATES[name])
