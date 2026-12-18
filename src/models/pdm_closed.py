"""PDM-Closed (Dauner et al., 2023), the rule-based planner of nuPlan's closed-loop track,
adapted to these replays (docs/v2_dev.md, "P3 plan").

At every planning tick, for every clip:
1. **Centerline.** The ego's lane and its successors up to 120 m ahead, taking at each fork a
   successor whose roadblock is on the route, else the straightest.
2. **Proposals.** The intelligent driver model (IDM) along the centerline shifted by 0, -1 or
   +1 m, with target speeds of 100, 80, 60, 40 and 20% of the speed limit: 15 proposals, each
   4 s at 0.1 s. The leading vehicle is the nearest one whose box overlaps the shifted lane
   ahead; a red light is a standing vehicle at the start of its lane connector.
3. **Forecasts.** Every vehicle at constant velocity from its last two observed frames.
4. **Scores.** An at-fault collision or leaving the drivable area sets a proposal's score to
   zero. Otherwise the score is a weighted mean of progress (5), time to collision (5) and
   comfort (2), nuPlan's weights; like the technical report (Dauner et al., 2023), speed limit
   compliance and nuPlan's making-progress multiplier are left out.
5. **Plan.** The best proposal (ties to the first: no offset, full speed), unless it collides
   within 2 s, when the planner brakes at 4.05 m/s^2 along the centerline instead (the
   report's emergency brake). The plan is the chosen positions at 0.5 to 3 s, in the ego
   frame. Without a centerline, the planner brakes straight ahead at 3 m/s^2.

The simplifications against the original are listed in docs/v2_dev.md.
"""
from contextlib import closing
from pathlib import Path as FilePath
import sqlite3

import numpy as np

from src.datasets.route import match_lanes
from src.datasets.scene_context import frame_rows
from src.models.bicycle import CENTER, LENGTH, WIDTH
from src.models.mpc import overlaps

SPEEDS = (1., .8, .6, .4, .2)
OFFSETS = (0., -1., 1.)
DT, STEPS = .1, 40
AHEAD = 120.
DEFAULT_LIMIT = 15.  # m/s, where the map gives no speed limit
IDM = dict(accel=1.5, decel=3., gap=1., headway=1.5, delta=10., hard=6.)  # the report's table 1; hard: our clip
WEIGHTS = dict(progress=5., ttc=5., comfort=2.)
COMFORT_ACCEL, COMFORT_JERK = (-4.05, 2.4), 4.13
TTC = (.3, .6, .9)
FRONT = CENTER + LENGTH/2  # rear axle to front bumper
REAR = LENGTH/2 - CENTER  # rear axle to rear bumper
EMERGENCY = 4.05, 2.  # m/s^2 of the emergency brake; seconds within which a collision triggers it
BLEND = 2.  # seconds over which a proposal moves from the ego's lateral offset to its own
STOPPED = .05  # m/s; a collision while the ego stands still is not its fault
PROGRESS = 5.  # m; below this best progress, progress does not tell proposals apart
RED = 1  # Lights.at code for red
TIMES = np.arange(STEPS + 1)*DT
PLAN = np.arange(5, 31, 5)  # steps at 0.5, 1, ..., 3 s


def read_limits(path):
    """Speed limit in m/s per lane key (lane fid, or minus the connector fid); missing where null."""
    with closing(sqlite3.connect(FilePath(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        limits = {int(k): float(v) for k, v in
                  db.execute("select lane_fid, speed_limit_mps from lanes_polygons where speed_limit_mps is not null")}
        limits.update({-int(k): float(v) for k, v in
                       db.execute("select fid, speed_limit_mps from lane_connectors where speed_limit_mps is not null")})
    return limits


class Road:
    """The map PDM-Closed plans on: centerlines and successors (src.features.hdmap.read_map), roadblocks
    (src.datasets.route.read_groups), the lane index, the drivable area (src.models.mpc.Drivable) and
    speed limits."""

    def __init__(self, lines, graph, groups, index, drivable, limits=None):
        self.lines, self.graph, self.groups, self.index, self.drivable = lines, graph, groups, index, drivable
        self.limits = limits or {}
        self.lengths = {k: float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum()) for k, v in lines.items()}

    def limit(self, key):
        return self.limits.get(int(key), DEFAULT_LIMIT)


class Path:
    """A polyline with the lane key of every point, and the arc length where each lane begins
    (by default, where its key first appears)."""

    def __init__(self, points, keys, begins=None):
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
        self.points, self.keys, self.begins = points[keep], keys[keep], begins
        seg = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(seg, axis=1)
        self.s = np.r_[0, np.cumsum(self.lengths)]
        self.tangent = seg/self.lengths[:, None]

    def at(self, s):
        """Positions (..., 2) and headings (...) at arc lengths s, extended straight past both ends."""
        s = np.asarray(s, float)
        j = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.lengths) - 1)
        t = self.tangent[j]
        xy = self.points[j] + t*(s - self.s[j])[..., None]
        return xy, np.arctan2(t[..., 1], t[..., 0])

    def project(self, xy):
        """Arc length and signed lateral offset (left positive) of points (p, 2)."""
        xy = np.atleast_2d(xy)
        rel = xy[:, None] - self.points[None, :-1]
        u = np.clip((rel*self.tangent[None]).sum(-1), 0, self.lengths[None])
        foot = self.points[None, :-1] + self.tangent[None]*u[..., None]
        dist = np.linalg.norm(xy[:, None] - foot, axis=-1)
        j = dist.argmin(1)
        rows = np.arange(len(xy))
        s = self.s[j] + u[rows, j]
        t = self.tangent[j]
        r = xy - self.points[j]
        return s, t[:, 0]*r[:, 1] - t[:, 1]*r[:, 0]

    def starts(self, key):
        """Arc length where lane key begins on the path, None if it is not on it."""
        if self.begins is not None:
            return self.begins.get(key)
        idx = np.flatnonzero(self.keys == key)
        return float(self.s[idx[0]]) if len(idx) else None


def successor(road, key, on_route):
    """The successor of key to follow: one on the route if any, the straightest first."""
    options = road.graph.get(key, [])
    if not options:
        return None
    line = road.lines[key]
    end = np.arctan2(*(line[-1] - line[-2])[::-1])

    def rank(k):
        nxt = road.lines[k]
        start = np.arctan2(*(nxt[1] - nxt[0])[::-1])
        turn = abs((start - end + np.pi) % (2*np.pi) - np.pi)
        return (road.groups.get(k) not in on_route, turn, k)
    return min(options, key=rank)


def centerline(road, pose, route=()):
    """The Path through the ego's lane and its successors, or None if no lane is near."""
    key = int(match_lanes(pose[None], road.index)[0]) or int(match_lanes(pose[None], road.index, reach=10.,
                                                                           turn=np.pi/2)[0])
    if not key:
        return None
    first = Path(road.lines[key], np.full(len(road.lines[key]), key))
    total = road.lengths[key] - float(first.project(pose[None, :2])[0][0])
    keys, on_route = [key], set(route)
    while total < AHEAD:
        nxt = successor(road, keys[-1], on_route)
        if nxt is None or nxt in keys:
            break
        keys.append(nxt)
        total += road.lengths[nxt]
    points = [road.lines[k] for k in keys]
    owners = [np.full(len(p), k) for k, p in zip(keys, points)]
    begins = dict(zip(keys, np.r_[0, np.cumsum([road.lengths[k] for k in keys])][:-1].tolist()))
    return Path(np.vstack(points), np.concatenate(owners), begins)


def agents_of(context, i, pose, radius=80.):
    """Vehicles of clip i near the ego: boxes (a, 5) [x, y, yaw, length, width] and velocities (a, 2),
    from the current frame and the one before it (constant velocity, zero if not seen before)."""
    now = frame_rows(context, i, context.frames[-1])
    before = frame_rows(context, i, context.frames[-2])
    near = np.linalg.norm(now[:, 1:3] - pose[:2], axis=1) <= radius if len(now) else np.zeros(0, bool)
    now = now[near]
    dt = float(context.times[i, -1] - context.times[i, -2])
    vel = np.zeros((len(now), 2))
    if len(before) and dt > 0:
        prev = {int(r[0]): r[1:3] for r in before}
        for j, r in enumerate(now):
            if int(r[0]) in prev:
                vel[j] = (r[1:3] - prev[int(r[0])])/dt
    return now[:, 1:6].astype(float), vel


def forecast(boxes, vel):
    """Boxes (STEPS+1, a, 5) at constant velocity."""
    out = np.repeat(boxes[None], STEPS + 1, 0)
    out[..., :2] += TIMES[:, None, None]*vel[None]
    return out


def brake(s0, v0, decel=IDM["decel"]):
    """Arc lengths (STEPS+1,) braking to a stop."""
    stop = v0/decel
    t = np.minimum(TIMES, stop)
    return s0 + v0*t - decel*t**2/2


def idm(s0, v0, target, leads):
    """Arc lengths and speeds (STEPS+1,) of one IDM rollout; leads is a list of (start, speed) of
    the rear of each leading object along the path."""
    p = IDM
    s, v = np.empty(STEPS + 1), np.empty(STEPS + 1)
    s[0], v[0] = s0, v0
    starts = np.array([l[0] for l in leads]) if leads else np.zeros(0)
    speeds = np.array([l[1] for l in leads]) if leads else np.zeros(0)
    acc = np.empty(STEPS)
    for t in range(STEPS):
        free = 1 - (v[t]/max(target, .1))**p["delta"]
        a = p["accel"]*free
        if len(starts):
            rear = starts + speeds*TIMES[t]
            gap = rear - (s[t] + FRONT)
            ahead = rear > s[t]
            if ahead.any():
                j = np.flatnonzero(ahead)[gap[ahead].argmin()]
                g = max(gap[j], .01)
                want = p["gap"] + max(0., v[t]*p["headway"] + v[t]*(v[t] - speeds[j])/(2*np.sqrt(p["accel"]*p["decel"])))
                a = p["accel"]*(free - (want/g)**2)
        acc[t] = a = float(np.clip(a, -p["hard"], p["accel"]))
        v[t + 1] = max(0., v[t] + a*DT)
        s[t + 1] = s[t] + v[t + 1]*DT
    return s, v, np.r_[acc, acc[-1]]


class PDMClosed:
    """A run_v2 planner. road is a Road; lights (scene_context.Lights) and routes (one tuple of
    roadblocks per clip) are optional."""

    def __init__(self, road, lights=None, routes=None):
        self.road, self.lights, self.routes = road, lights, routes
        self.fallbacks = dict(no_lane=0, all_zero=0, emergency=0)

    def plan(self, context):
        poses = context.history[:, -1]
        return np.stack([self.plan_one(context, i, poses[i]) for i in range(len(poses))])

    def plan_one(self, context, i, pose):
        speed = float(context.state[i, 3])
        path = centerline(self.road, pose, self.routes[i] if self.routes is not None else ())
        if path is None:
            self.fallbacks["no_lane"] += 1
            return np.stack([brake(0., speed)[PLAN], np.zeros(len(PLAN))], -1)
        boxes, vel = agents_of(context, i, pose)
        future = forecast(boxes, vel)
        s0, d0 = (float(x[0]) for x in path.project(pose[None, :2]))
        limit = self.road.limit(path.keys[min(np.searchsorted(path.s, s0), len(path.keys) - 1)])
        stops = self.red_stops(context, i, path, s0)
        proposals = []
        for offset in OFFSETS:
            leads = self.leads(path, boxes, vel, offset, s0) + [(x, 0.) for x in stops]
            for share in SPEEDS:
                s, v, a = idm(s0, speed, share*limit, leads)
                d = offset + (d0 - offset)*np.clip(1 - TIMES/BLEND, 0, None)
                xy, heading = path.at(s)
                normal = np.stack([-np.sin(heading), np.cos(heading)], -1)
                proposals.append(dict(s=s, v=v, a=a, pose=np.column_stack([xy + normal*d[:, None], heading])))
        scores = self.last_scores = self.score(proposals, future)
        self.fallbacks["all_zero"] += int(scores.max() <= 0)
        best = int(scores.argmax())
        if self.last_soon[best]:
            self.fallbacks["emergency"] += 1
            xy, heading = path.at(brake(s0, speed, EMERGENCY[0]))
            chosen = np.column_stack([xy, heading])
        else:
            chosen = proposals[best]["pose"]
        c, sn = np.cos(pose[2]), np.sin(pose[2])
        rel = chosen[PLAN, :2] - pose[:2]
        return np.stack([c*rel[:, 0] + sn*rel[:, 1], -sn*rel[:, 0] + c*rel[:, 1]], -1)

    def red_stops(self, context, i, path, s0):
        """Arc lengths of the starts of red lane connectors on the path that the ego has not
        wholly entered (its rear bumper is not past the start)."""
        if self.lights is None:
            return []
        out = []
        for key in dict.fromkeys(path.keys.tolist()):
            if key < 0 and self.lights.at(i, context.current, int(-key)) == RED:
                start = path.starts(key)
                if start is not None and start >= s0 - REAR:
                    out.append(start)
        return out

    @staticmethod
    def leads(path, boxes, vel, offset, s0):
        """(rear arc length, along-track speed) of vehicles whose boxes overlap the shifted lane ahead."""
        if not len(boxes):
            return []
        s, d = path.project(boxes[:, :2])
        _, heading = path.at(s)
        t = np.stack([np.cos(heading), np.sin(heading)], -1)
        along = (vel*t).sum(1)
        half = np.abs(np.cos(boxes[:, 2] - heading))*boxes[:, 4]/2 + np.abs(np.sin(boxes[:, 2] - heading))*boxes[:, 3]/2
        overlap = np.abs(d - offset) <= WIDTH/2 + half
        ahead = s > s0
        reach = np.abs(np.cos(boxes[:, 2] - heading))*boxes[:, 3]/2 + np.abs(np.sin(boxes[:, 2] - heading))*boxes[:, 4]/2
        return [(float(s[j] - reach[j]), float(along[j])) for j in np.flatnonzero(overlap & ahead)]

    def score(self, proposals, future):
        """Scores (n,); also sets last_soon, whether each proposal collides within EMERGENCY[1] s."""
        n = len(proposals)
        s0 = proposals[0]["s"][0]
        poses = np.stack([p["pose"] for p in proposals])
        speeds = np.stack([p["v"] for p in proposals])
        accel = np.stack([p["a"] for p in proposals])
        progress = np.stack([p["s"][-1] for p in proposals]) - s0
        collide = np.zeros(n, bool)
        self.last_soon = np.zeros(n, bool)
        ttc = np.ones(n)
        if future.shape[1]:
            hit = overlaps(poses[:, :, None], future[None], LENGTH, WIDTH)
            start = hit[:, :1].copy()  # already touching at the start: nothing a proposal can change
            hit &= ~start
            c, sn = np.cos(poses[..., 2]), np.sin(poses[..., 2])
            cx = poses[..., 0] + CENTER*c
            cy = poses[..., 1] + CENTER*sn
            u = c[..., None]*(future[None, ..., 0] - cx[..., None]) + sn[..., None]*(future[None, ..., 1] - cy[..., None])
            fault = hit & (speeds[..., None] > STOPPED) & (u > -LENGTH/2)
            collide = fault[:, 1:].any((1, 2))
            within = int(round(EMERGENCY[1]/DT))
            self.last_soon = (hit & (speeds[..., None] > STOPPED))[:, 1:within + 1].any((1, 2))
            for tau in TTC:
                ahead = poses.copy()
                ahead[..., 0] += speeds*tau*c
                ahead[..., 1] += speeds*tau*sn
                shift = int(round(tau/DT))
                later = np.concatenate([future[shift:], np.repeat(future[-1:], shift, 0)])
                soon = overlaps(ahead[:, :, None], later[None], LENGTH, WIDTH) & ~start
                soon &= (speeds[..., None] > STOPPED)
                ttc = np.where(soon[:, 1:].any((1, 2)), 0., ttc)
        corners = self.corners(poses)
        outside = self.road.drivable.outside(corners)
        leaves = (outside[:, 1:] & ~outside[:, :1]).any((1, 2))
        valid = ~collide & ~leaves
        best = progress[valid].max() if valid.any() else 0.
        ratio = np.clip(progress/best, 0, 1) if best > PROGRESS else np.ones(n)
        jerk = np.abs(np.diff(accel, axis=1))/DT
        comfort = ((accel >= COMFORT_ACCEL[0]) & (accel <= COMFORT_ACCEL[1])).all(1) & (jerk <= COMFORT_JERK).all(1)
        self.last_checks = dict(collide=collide, leaves=leaves)
        w = WEIGHTS
        weighted = (w["progress"]*ratio + w["ttc"]*ttc + w["comfort"]*comfort)/sum(w.values())
        return np.where(valid, weighted, 0.)

    @staticmethod
    def corners(poses):
        """Ego box corners (n, steps, 4, 2) from rear-axle poses."""
        c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
        cx, cy = poses[..., 0] + CENTER*c, poses[..., 1] + CENTER*s
        out = []
        for du, dv in ((LENGTH/2, WIDTH/2), (LENGTH/2, -WIDTH/2), (-LENGTH/2, WIDTH/2), (-LENGTH/2, -WIDTH/2)):
            out.append(np.stack([cx + du*c - dv*s, cy + du*s + dv*c], -1))
        return np.stack(out, -2)
