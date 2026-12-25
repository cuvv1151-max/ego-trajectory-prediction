"""Vehicles that react to the ego vehicle in the six-second replay (v7/plan.md).

In the replays of rounds 6 to 9 every other vehicle follows its recording, so a driver behind the
ego vehicle does not brake when the simulated car is slower than the recorded one was. Here a vehicle
still keeps to the path of its recording, and to its timing while nothing new is in its way. When the
ego vehicle, or a vehicle that is itself held up, blocks that path and the intelligent driver model
(IDM; Treiber, Hennecke and Helbing, 2000) asks for clearly harder braking than was recorded, IDM
takes over its speed until it has caught up with its recording. So a vehicle can be later than
recorded, never earlier, and it never leaves its path.
"""
from dataclasses import dataclass, replace

import numpy as np

from src.models.bicycle import CENTER, LENGTH, WIDTH
from src.simulation.runner_v2 import FRAMES, visible

NOW = 4  # the frame of t = 0
STEPS = FRAMES-NOW  # frames from t = 0 on, one per 0.1 s
STRIDE = .5  # m between the points kept of a recorded path
SMOOTH = 3  # frames on each side for speeds and accelerations along a recording
MOVES = .05  # m; a vehicle with less of its path left stands still
CAUGHT_UP = .1, 1.  # m behind the recording and m/s of difference at which a vehicle rejoins it
FAR = 1e5  # m; keeps the arc lengths of different vehicles apart in one sorted array


@dataclass(frozen=True)
class Driver:
    """An IDM driver. The first four defaults are those of nuPlan's reactive vehicles."""
    gap: float = 1.  # m, bumper to bumper when standing
    headway: float = 1.5  # s
    accel: float = 1.  # m/s^2
    decel: float = 2.  # m/s^2, comfortable
    hardest: float = 8.  # m/s^2, the strongest braking there is
    takeover: float = 1.  # m/s^2 of braking beyond the recorded one at which IDM takes over
    reaction: int = 0  # frames for which that must have been needed before braking starts
    look: float = 100.  # m of path that a driver watches


def touch(a, b):
    """Separating-axis test between boxes [centre x, y, yaw, length, width]; the arrays broadcast."""
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    dx, dy = b[..., 0]-a[..., 0], b[..., 1]-a[..., 1]
    u, v = c*dx+s*dy, c*dy-s*dx
    turn = b[..., 2]-a[..., 2]
    p, q = np.cos(turn), np.sin(turn)
    la, wa, lb, wb = a[..., 3]/2, a[..., 4]/2, b[..., 3]/2, b[..., 4]/2
    return ((np.abs(u) <= la+lb*np.abs(p)+wb*np.abs(q)) & (np.abs(v) <= wa+lb*np.abs(q)+wb*np.abs(p)) &
            (np.abs(u*p+v*q) <= lb+la*np.abs(p)+wa*np.abs(q)) & (np.abs(v*p-u*q) <= wb+la*np.abs(q)+wa*np.abs(p)))


def ego_box(state):
    """The modelled ego rectangle of rear-axle states [x, y, yaw, ...]."""
    c, s = np.cos(state[..., 2]), np.sin(state[..., 2])
    return np.stack([state[..., 0]+CENTER*c, state[..., 1]+CENTER*s, state[..., 2],
                     np.full_like(c, LENGTH), np.full_like(c, WIDTH)], -1)


def near(angle, reference):
    """The angle, turned by full circles to the closest to the reference."""
    return reference+np.angle(np.exp(1j*(angle-reference)))


class Tracks:
    """The recorded vehicles of a batch of clips, sorted by clip: their boxes from t = 0 on, and the
    path of each vehicle's centre with the distance and speed along it."""

    def __init__(self, boxes, offsets, times):
        self.n = len(times)
        counts = np.diff(offsets)
        if len(counts) != self.n*FRAMES or counts.sum() != len(boxes):
            raise ValueError("offsets must describe 65 frames per clip")
        self.group = np.repeat(np.arange(self.n*FRAMES), counts)  # clip*65 + frame of every row
        key, vehicle = np.unique(self.group//FRAMES*10**7+boxes[:, 0].astype(np.int64), return_inverse=True)
        self.clip, self.ident = key//10**7, key % 10**7
        self.row = np.full((len(key), FRAMES), -1)
        self.row[vehicle, self.group % FRAMES] = np.arange(len(boxes))
        if (self.row >= 0).sum() != len(boxes):
            raise ValueError("A vehicle appears twice in one frame")
        self.t = np.asarray(times)[:, NOW:]
        self.seen = self.row[:, NOW:] >= 0
        some, frame = self.seen.any(1), np.arange(STEPS)
        self.first = np.where(some, self.seen.argmax(1), STEPS)  # first and last sighting from t = 0 on
        self.last = np.where(some, STEPS-1-self.seen[:, ::-1].argmax(1), -1)
        self.known = (frame >= self.first[:, None]) & (frame <= self.last[:, None])
        self.box = self.fill(boxes)
        self.trace_paths()

    def fill(self, boxes):
        """Recorded boxes (vehicles, 61, 5) between the first and last sighting, interpolated in gaps."""
        out = np.zeros((len(self.clip), STEPS, 5))
        v, j = np.nonzero(self.seen)
        out[v, j] = boxes[self.row[v, NOW+j], 1:6]
        gaps = self.known & ~self.seen
        for v in np.flatnonzero(gaps.any(1)):
            have, miss, t = np.flatnonzero(self.seen[v]), np.flatnonzero(gaps[v]), self.t[self.clip[v]]
            columns = out[v, have].copy()
            columns[:, 2] = np.unwrap(columns[:, 2])
            out[v, miss] = np.column_stack([np.interp(t[miss], t[have], c) for c in columns.T])
        return out

    def trace_paths(self):
        """Keep a path point every STRIDE metres, so that jitter of a standing vehicle adds no distance."""
        m = len(self.clip)
        rows, at = np.arange(m), np.zeros((m, 4))  # the last point kept: arc length, x, y, yaw
        self.dist = np.zeros((m, STEPS))  # distance travelled along the path, never decreasing
        farthest, points = np.zeros(m), []
        for j in range(STEPS):
            here, new = self.known[:, j], self.first == j
            box = self.box[:, j]
            at[new] = np.column_stack([np.zeros(new.sum()), box[new, :3]])
            step = np.hypot(box[:, 0]-at[:, 1], box[:, 1]-at[:, 2])
            keep = here & (new | (step >= STRIDE))
            farthest = np.where(here, np.maximum(farthest, at[:, 0]+step), farthest)
            at[keep] = np.column_stack([at[keep, 0]+step[keep], box[keep, :2], near(box[keep, 2], at[keep, 3])])
            points.append(np.column_stack([rows[keep], at[keep]]))
            self.dist[here, j] = farthest[here]
        self.end = farthest
        some = np.flatnonzero(self.last >= 0)
        final = self.box[some, self.last[some]]
        points.append(np.column_stack([some, self.end[some], final[:, :2], near(final[:, 2], at[some, 3])]))
        points = np.concatenate(points)
        points = points[np.argsort(points[:, 0]*FAR+points[:, 1], kind="stable")]
        owner = points[:, 0].astype(int)
        self.points = points[:, 1:]
        self.line = owner*FAR+points[:, 1]
        self.start, self.stop = np.searchsorted(owner, rows), np.searchsorted(owner, rows, side="right")
        self.low, self.high = np.full((m, 2), np.inf), np.full((m, 2), -np.inf)
        np.minimum.at(self.low, owner, points[:, 2:4])
        np.maximum.at(self.high, owner, points[:, 2:4])
        self.speed = self.slope(self.dist)
        self.accel = self.slope(self.speed)
        self.top = self.speed.max(1)

    def slope(self, values):
        """Change per second of values (vehicles, 61) over SMOOTH frames on each side."""
        v, j = np.arange(len(values))[:, None], np.arange(STEPS)
        a = np.clip(np.maximum(j-SMOOTH, self.first[:, None]), 0, STEPS-1)
        b = np.clip(np.minimum(j+SMOOTH, self.last[:, None]), 0, STEPS-1)
        t = self.t[self.clip]
        span = np.where(self.known, t[v, b]-t[v, a], 0.)
        return np.divide(values[v, b]-values[v, a], span, out=np.zeros_like(values), where=span > 0)

    def place(self, v, s):
        """x, y and yaw at distance s along the paths of vehicles v."""
        s = np.clip(s, 0, self.end[v])
        k = np.clip(np.searchsorted(self.line, v*FAR+s, side="right")-1, self.start[v], self.stop[v]-2)
        p, q = self.points[k], self.points[k+1]
        length = q[..., 0]-p[..., 0]
        share = np.divide(s-p[..., 0], length, out=np.zeros_like(s), where=length > 1e-9)
        return p[..., 1:]+share[..., None]*(q[..., 1:]-p[..., 1:])


class Traffic:
    """The vehicles of a batch of clips as they are now. d holds boxes, offsets and times as in the
    replay caches. Without a driver, every vehicle follows its recording to the end."""

    def __init__(self, d, driver=Driver()):
        self.d, self.driver = d, driver
        self.untouched = True  # no vehicle has left its recording so far
        if driver is None:
            return
        self.tracks = tr = Tracks(d["boxes"], d["offsets"], d["times"])
        m = len(tr.clip)
        self.box = tr.box.copy()  # where the vehicles are, up to the current frame
        self.recorded = np.ones(m, bool)  # follows its recording
        self.gone = np.zeros(m, bool)  # was held up, and is now past the end of its recorded path
        self.s, self.v = np.zeros(m), np.zeros(m)  # distance and speed of the vehicles that IDM moves
        self.waited = np.zeros(m, int)
        self.reacted = np.zeros(m, bool)
        self.lag = np.zeros(m)  # the farthest a vehicle has been behind its recording
        self.braking = np.zeros(m)  # the strongest braking under IDM
        self.lay_rows()

    def lay_rows(self):
        """Room for every vehicle in every frame after its first sighting. The recorded rows keep their
        order. Rows without a recording stand behind them, hidden until they are needed."""
        tr = self.tracks
        v, j = np.nonzero((np.arange(STEPS) > tr.first[:, None]) & ~tr.seen & (tr.end > MOVES)[:, None])
        group = np.concatenate([tr.group, tr.clip[v]*FRAMES+NOW+j])
        order = np.argsort(group, kind="stable")
        place = np.empty(len(order), int)
        place[order] = np.arange(len(order))
        self.slot = np.where(tr.seen, place[tr.row[:, NOW:]], -1)
        self.slot[v, j] = place[len(tr.group):]
        spare = np.zeros((len(v), 6))
        spare[:, 0] = tr.ident[v]
        self.data = np.concatenate([self.d["boxes"], spare])[order]
        self.shown = order < len(tr.group)
        self.group = group[order]
        self.live = None

    def rows(self):
        """boxes and offsets in the layout of the replay caches, with the vehicles where they are now.
        Frames after the current one still hold the recording."""
        if self.untouched:
            return self.d["boxes"], self.d["offsets"]
        if self.live is None:
            counts = np.bincount(self.group[self.shown], minlength=self.tracks.n*FRAMES)
            self.live = self.data[self.shown], np.r_[0, np.cumsum(counts)]
        return self.live

    def timing(self, v, j):
        """Distance and speed of the recordings of vehicles v at frame j, at constant speed after their end."""
        tr = self.tracks
        k, c = np.minimum(j, tr.last[v]), tr.clip[v]
        return tr.dist[v, k]+tr.speed[v, k]*(tr.t[c, j]-tr.t[c, k]), tr.speed[v, k]

    def pairs(self, j, here, left, ego):
        """A vehicle and something that may stand on its path: the ego vehicle (-1), or another vehicle
        when one of the two has left its recording. Two recorded vehicles have settled it already."""
        tr = self.tracks
        radius = np.hypot(self.box[:, j, 3], self.box[:, j, 4])/2

        def may_meet(v, centre, reach):
            """The other's centre lies within reach of the rectangle around the path."""
            return ((centre >= tr.low[v]-reach[:, None]) & (centre <= tr.high[v]+reach[:, None])).all(1)

        mover = here & (left > MOVES)
        v = np.flatnonzero(mover)
        v = v[may_meet(v, ego[tr.clip[v], :2], np.hypot(LENGTH, WIDTH)/2+radius[v])]
        first, second = [v], [np.full(len(v), -1)]
        held = np.flatnonzero(here & ~self.recorded)
        if len(held):
            low, high = (np.searchsorted(tr.clip, tr.clip[held], side=side) for side in ("left", "right"))
            count = high-low
            other = np.arange(count.sum())-np.repeat(np.cumsum(count)-count, count)+np.repeat(low, count)
            held = np.repeat(held, count)
            keep = here[other] & (other != held)
            held, other = held[keep], other[keep]
            still = self.recorded[other]  # two held vehicles meet in both orders above
            v, w = np.r_[held, other[still]], np.r_[other, held[still]]
            keep = mover[v] & may_meet(v, self.box[w, j, :2], radius[v]+radius[w])
            first.append(v[keep])
            second.append(w[keep])
        return np.concatenate(first), np.concatenate(second)

    def wanted(self, speed, closing, gap=0., headway=0.):
        """IDM's desired gap s*."""
        idm = self.driver
        return gap+np.maximum(0., speed*headway+speed*closing/(2*np.sqrt(idm.accel*idm.decel)))

    def pressure(self, j, here, s, speed, state):
        """Desired over actual gap for every vehicle, the largest over all that blocks its path; 0 if free."""
        tr, idm = self.tracks, self.driver
        out = np.zeros(len(s))
        ego = ego_box(state)
        v, w = self.pairs(j, here, tr.end-s, ego)
        if not len(v):
            return out
        other = np.where((w < 0)[:, None], ego[tr.clip[v]], self.box[w, j])
        pace = np.where(w < 0, state[tr.clip[v], 3], speed[w])
        size = self.box[v, j, 3:5]
        reach = np.minimum(tr.end[v]-s[v], idm.look)
        ahead = np.minimum(np.arange(int(np.ceil(reach.max()))+1), reach[:, None])  # a box every metre of path
        pose = tr.place(np.broadcast_to(v[:, None], ahead.shape), s[v][:, None]+ahead)
        hit = touch(np.concatenate([pose, np.broadcast_to(size[:, None], (*ahead.shape, 2))], 2), other[:, None])
        # What touches the vehicle already, from beside or behind, is not for it to avoid.
        front = (other[:, 0]-pose[:, 0, 0])*np.cos(pose[:, 0, 2])+(other[:, 1]-pose[:, 0, 1])*np.sin(pose[:, 0, 2]) > 0
        blocked = np.flatnonzero(hit.any(1) & (front | ~hit[:, 0]))
        if not len(blocked):
            return out
        v, other, pace, size = v[blocked], other[blocked], pace[blocked], size[blocked]
        k = hit[blocked].argmax(1)
        free, gap = ahead[blocked, np.maximum(k-1, 0)], ahead[blocked, k]
        for _ in range(4):  # to 6 cm
            middle = (free+gap)/2
            yes = touch(np.column_stack([tr.place(v, s[v]+middle), size]), other)
            free, gap = np.where(yes, free, middle), np.where(yes, middle, gap)
        along = pace*np.cos(other[:, 2]-tr.place(v, s[v]+gap)[:, 2])
        np.maximum.at(out, v, self.wanted(speed[v], speed[v]-along, idm.gap, idm.headway)/np.maximum(gap, .1))
        return out

    def step(self, tick, state):
        """Move every vehicle from frame tick to the next, given the ego states (n, 6) at that frame."""
        if self.driver is None:
            return
        tr, idm, j = self.tracks, self.driver, tick
        here = np.where(self.recorded, tr.known[:, j], ~self.gone)
        s = np.where(self.recorded, tr.dist[:, j], self.s)
        speed = np.where(self.recorded, tr.speed[:, j], self.v)
        pressure = self.pressure(j, here, s, speed, state)
        need = here & self.recorded & (pressure > 1) & (
            idm.accel*(1-pressure**2) < np.minimum(tr.accel[:, j], 0)-idm.takeover)
        self.waited = np.where(need, self.waited+1, 0)
        take = need & (self.waited > idm.reaction)
        self.recorded[take], self.reacted[take] = False, True
        self.s[take], self.v[take] = s[take], speed[take]
        v = np.flatnonzero(here & ~self.recorded)
        if not len(v):
            return
        self.untouched, self.live = False, None
        s0, v0 = self.s[v], self.v[v]
        dt = tr.t[tr.clip[v], j+1]-tr.t[tr.clip[v], j]
        goal, goal_speed = self.timing(v, j)  # its own recording, approached like a vehicle ahead, without a gap
        own = self.wanted(v0, v0-goal_speed)/np.maximum(goal-s0, MOVES)
        accel = idm.accel*(1-(v0/np.maximum(tr.top[v], .5))**4-np.maximum(pressure[v], own)**2)
        v1 = np.maximum(0., v0+np.clip(accel, -idm.hardest, idm.accel)*dt)
        goal, goal_speed = self.timing(v, j+1)
        s1 = np.minimum(s0+(v0+v1)/2*dt, goal)
        self.s[v], self.v[v] = s1, v1
        self.lag[v] = np.maximum(self.lag[v], goal-s1)
        self.braking[v] = np.maximum(self.braking[v], (v0-v1)/dt)
        over = j+1 > tr.last[v]
        self.gone[v] = over & (s1 >= tr.end[v]-1e-6)
        self.recorded[v] = (~over & (pressure[v] < 1) & (goal-s1 < CAUGHT_UP[0]) &
                            (np.abs(v1-goal_speed) < CAUGHT_UP[1]))
        v = v[~self.gone[v] & ~self.recorded[v]]
        self.box[v, j+1] = np.column_stack([tr.place(v, self.s[v]), self.box[v, j, 3:5]])
        slot = self.slot[v, j+1]
        self.data[slot, 1:] = self.box[v, j+1]
        self.shown[slot] = True


class Reacting:
    """Shows a planner and an executor the vehicles as they are now instead of as recorded, and moves
    them after each command. Goes to runner_v2.run_v2 as planner and as executor."""

    def __init__(self, planner, executor, traffic):
        self.planner, self.executor, self.traffic = planner, executor, traffic

    def plan(self, context):
        boxes, offsets = visible(*self.traffic.rows(), context.current)
        return self.planner.plan(replace(context, boxes=boxes, offsets=offsets))

    def __call__(self, state, plan, tick):
        if hasattr(self.executor, "traffic"):
            self.executor.traffic.boxes, self.executor.traffic.offsets = self.traffic.rows()
        command = self.executor(state, plan, tick)
        self.traffic.step(tick, state)
        return command
