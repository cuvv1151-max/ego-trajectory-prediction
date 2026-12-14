"""Sampling MPC executor for round 7 (docs/round7_plan.md, 7a).

At every 0.1 s tick each episode tries 25 candidates: the pursuit tracker's command plus a
fixed acceleration and steering offset, held for 3 s and rolled through the bicycle model.
The cheapest candidate's command is applied for one tick. Only the current plan, the vehicles
observed now and about 0.5 s earlier, and the mapped drivable area are used.
"""
import numpy as np
from PIL import Image, ImageDraw

from src.models.bicycle import CENTER, DT, LENGTH, WIDTH, pursuit, step

ACCEL = (-4., -2., -1., 0., 1.)
STEER = (-.08, -.04, 0., .04, .08)
HORIZON = 30
DISCOUNT = .9 ** np.arange(1, HORIZON+1)
TRACK, ACC, JERK = 1., .01, .01
# Contact weights {100, 1000} per Amendment 1 of docs/round7_plan.md (registered: {10, 100}).
GRID = tuple(dict(contact=c, map=m, margin=g) for c in (100., 1000.) for m in (1., 10.) for g in (0., .5))
MAX_ACCEL = 2.5
CHUNK = 1500
EPISODES = 1000


def library(accel=ACCEL, steer=STEER):
    """Offsets with the unmodified pursuit command first, so ties keep the tracker's choice."""
    rows = [(a, s) for a in accel for s in steer]
    rows.sort(key=lambda r: (r != (0., 0.),))
    return np.array(rows, float)


class Drivable:
    """Union of lane, connector and intersection polygons, rasterized for the rear-point test.

    A polygon given as (exterior, hole, ...) covers its exterior minus its holes, as in the
    map-departure metric; holes never remove area covered by another polygon.
    """

    def __init__(self, rings, resolution=.5, pad=60.):
        pts = np.vstack([r[0] if isinstance(r, tuple) else r for r in rings])
        self.lo, self.res = pts.min(0)-pad, resolution
        w, h = (np.ceil((pts.max(0)+pad-self.lo)/resolution).astype(int)+1).tolist()
        img = Image.new("1", (w, h), 0)
        draw = ImageDraw.Draw(img)
        holed = []
        for r in rings:
            if isinstance(r, tuple) and len(r) > 1:
                holed.append(r)
                continue
            r = r[0] if isinstance(r, tuple) else r
            draw.polygon([tuple(p) for p in ((r-self.lo)/self.res).tolist()], fill=1, outline=1)
        self.mask = np.array(img, bool)
        for exterior, *holes in holed:
            pix = (exterior-self.lo)/self.res
            u0, v0 = np.floor(pix.min(0)).astype(int)-1
            u1, v1 = np.ceil(pix.max(0)).astype(int)+2
            local = Image.new("1", (int(u1-u0), int(v1-v0)), 0)
            ld = ImageDraw.Draw(local)
            ld.polygon([tuple(p) for p in (pix-(u0, v0)).tolist()], fill=1, outline=1)
            for hole in holes:
                ld.polygon([tuple(p) for p in ((hole-self.lo)/self.res-(u0, v0)).tolist()], fill=0, outline=0)
            self.mask[v0:v1, u0:u1] |= np.asarray(local, bool)

    def outside(self, xy):
        u = np.rint((xy[..., 0]-self.lo[0])/self.res).astype(np.int64)
        v = np.rint((xy[..., 1]-self.lo[1])/self.res).astype(np.int64)
        h, w = self.mask.shape
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        out = np.ones(u.shape, bool)
        out[ok] = ~self.mask[v[ok], u[ok]]
        return out


def frame_rows(offsets, frame):
    """Episode index and box row of every vehicle in the given frame of each episode."""
    idx = np.arange(len(frame))*65 + frame
    start, end = offsets[idx], offsets[idx+1]
    counts = end-start
    ep = np.repeat(np.arange(len(frame)), counts)
    rows = np.arange(counts.sum()) - np.repeat(np.cumsum(counts)-counts, counts) + np.repeat(start, counts)
    return ep, rows


class Traffic:
    """Vehicles observed at a tick, with constant velocity from the latest frame at least 0.5 s older."""

    def __init__(self, boxes, offsets, times):
        self.boxes, self.offsets, self.times = boxes, np.asarray(offsets), times

    def at(self, tick):
        n = len(self.times)
        frame = np.full(n, 4+tick)
        now = self.times[:, 4+tick]
        earlier = (self.times <= (now-.5+1e-3)[:, None]).sum(1)-1
        ep, rows = frame_rows(self.offsets, frame)
        pep, prows = frame_rows(self.offsets, earlier)
        box = self.boxes[rows]
        key = ep.astype(np.int64)*10**7 + box[:, 0].astype(np.int64)
        pkey = pep.astype(np.int64)*10**7 + self.boxes[prows, 0].astype(np.int64)
        vel = np.zeros((len(key), 2))
        if len(pkey) and len(key):
            order = np.argsort(pkey)
            pos = np.minimum(np.searchsorted(pkey[order], key), len(order)-1)
            found = pkey[order][pos] == key
            prev = self.boxes[prows[order[pos[found]]], 1:3]
            dt = (now-self.times[np.arange(n), earlier])[ep[found]]
            vel[found] = (box[found, 1:3]-prev)/dt[:, None]
        return ep, box[:, 1:6], vel


def overlaps(ego, actors, length, width):
    """Separating-axis test between rear-axle ego poses and actor boxes [x, y, yaw, length, width]."""
    c, s = np.cos(ego[..., 2]), np.sin(ego[..., 2])
    dx = actors[..., 0]-ego[..., 0]-CENTER*c
    dy = actors[..., 1]-ego[..., 1]-CENTER*s
    u, v = c*dx+s*dy, c*dy-s*dx
    h = actors[..., 2]-ego[..., 2]
    a, b = np.cos(h), np.sin(h)
    l, w = actors[..., 3]/2, actors[..., 4]/2
    return ((abs(u) <= length/2+l*abs(a)+w*abs(b)) &
            (abs(v) <= width/2+l*abs(b)+w*abs(a)) &
            (abs(u*a+v*b) <= l+length/2*abs(a)+width/2*abs(b)) &
            (abs(v*a-u*b) <= w+length/2*abs(b)+width/2*abs(a)))


def rollout(state, command):
    """Hold each candidate command for the horizon. Returns (n, K, HORIZON, 6) states."""
    n, k = command.shape[:2]
    s = np.repeat(state, k, axis=0)
    flat = command.reshape(n*k, 2)
    out = np.empty((n*k, HORIZON, 6))
    for j in range(HORIZON):
        s = step(s, flat)
        out[:, j] = s
    return out.reshape(n, k, HORIZON, 6)


class MPC:
    def __init__(self, drivable, traffic, contact, map, margin, offsets=None):
        self.drivable, self.traffic = drivable, traffic
        self.contact, self.map, self.margin = contact, map, margin
        self.offsets = library() if offsets is None else np.asarray(offsets, float)
        self.choices = []

    def costs(self, state, plan, tick, roll):
        n, k = roll.shape[:2]
        elapsed = (tick % 5)*DT
        steps = (5*np.arange(1, 7) - round(elapsed/DT))-1
        gap = roll[:, :, steps, :2]-plan[:, None, :, :]
        cost = TRACK*(gap**2).sum((2, 3))
        acc = roll[..., 5]
        prev = np.concatenate([np.repeat(state[:, None, 5:6], k, 1), acc[:, :, :-1]], 2)
        cost += ACC*(acc**2).sum(2) + JERK*((acc-prev)**2).sum(2)
        if self.map:
            cost += self.map*(self.drivable.outside(roll[..., :2])*DISCOUNT).sum(2)
        return cost

    def contacts(self, state, roll, tick, rows):
        """Predicted overlaps per episode, candidate and step. rows: this chunk's traffic."""
        n, k = roll.shape[:2]
        hit = np.zeros((n, k, HORIZON), bool)
        ep, box, vel = rows
        if not len(ep):
            return hit
        t = HORIZON*DT
        reach = (state[ep, 3]*t + .5*MAX_ACCEL*t*t + np.linalg.norm(vel, axis=1)*t
                 + np.hypot(LENGTH/2+CENTER, WIDTH/2) + 1.5*self.margin + np.hypot(box[:, 3], box[:, 4])/2)
        near = np.linalg.norm(box[:, :2]-state[ep, :2], axis=1) <= reach
        ep, box, vel = ep[near], box[near], vel[near]
        times = DT*np.arange(1, HORIZON+1)
        length, width = LENGTH+2*self.margin, WIDTH+2*self.margin
        for part in np.array_split(np.arange(len(ep)), max(1, -(-len(ep)//CHUNK))):
            if not len(part):
                continue
            centre = box[part, None, :2] + vel[part, None, :]*times[None, :, None]
            actors = np.concatenate([centre, np.broadcast_to(box[part, None, 2:], (len(part), HORIZON, 3))], 2)
            yes = overlaps(roll[ep[part]], actors[:, None], length, width)
            np.logical_or.at(hit, ep[part], yes)
        return hit

    def __call__(self, state, plan, tick):
        base = pursuit(state, plan, (tick % 5)*DT)
        command = base[:, None, :] + self.offsets[None]
        n = len(state)
        best = np.zeros(n, int)
        if len(self.offsets) > 1 or self.offsets.any():
            traffic = self.traffic.at(tick) if self.contact else (np.zeros(0, int), None, None)
            for idx in np.array_split(np.arange(n), max(1, -(-n//EPISODES))):
                roll = rollout(state[idx], command[idx])
                cost = self.costs(state[idx], plan[idx], tick, roll)
                if self.contact:
                    mine = (traffic[0] >= idx[0]) & (traffic[0] <= idx[-1])
                    rows = (traffic[0][mine]-idx[0], traffic[1][mine], traffic[2][mine])
                    cost += self.contact*(self.contacts(state[idx], roll, tick, rows)*DISCOUNT).sum(2)
                best[idx] = cost.argmin(1)
        self.choices.append(best)
        return command[np.arange(n), best]
