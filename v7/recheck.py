"""Independent recomputation of V7 from the saved ego traces (v7/plan.md, section 9).

    python -m v7.recheck DRIVES RUNS OUT [EVERY]

Written from the plan's text, without v7/traffic.py, v7/loop.py or the repository's metrics: one vehicle after the
other in plain loops, with rectangles and contacts from shapely. The ego traces are taken as given; the other
vehicles are moved again, and overlap, its side, and which vehicles reacted are counted again. DRIVES holds the
prepared drives, RUNS one folder per mode and system, OUT receives one csv. EVERY n takes every n-th drive.
"""
import csv
import math
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

S0, HEADWAY, A, B = 1., 1.5, 1., 2.
MODES = dict(recorded=None, reacting=(HEADWAY, 8., 0), careless=(1., 4., 0), slow=(HEADWAY, 8., 10))


def rectangle(x, y, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(a*length/2, b*width/2) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return Polygon([(x+c*u-s*v, y+s*u+c*v) for u, v in corners])


def ego_rectangle(x, y, yaw):
    return x+1.4*math.cos(yaw), y+1.4*math.sin(yaw), yaw, 5., 2.


class Car:
    def __init__(self, rows, t):
        """rows: {frame from t = 0: (x, y, yaw, length, width)}; t: the 61 times of the clip."""
        self.rows, self.t = rows, t
        self.first, self.last = min(rows), max(rows)
        kept, self.dist, far = None, {}, 0.
        self.path = []  # (distance, x, y, yaw)
        for j in range(self.first, self.last+1):
            x, y, yaw = self.at(j)[:3]
            if kept is None:
                kept = (0., x, y, yaw)
                self.path.append(kept)
            step = math.hypot(x-kept[1], y-kept[2])
            far = max(far, kept[0]+step)
            if step >= .5:
                turn = (yaw-kept[3]+math.pi) % (2*math.pi)-math.pi
                kept = (kept[0]+step, x, y, kept[3]+turn)
                self.path.append(kept)
            self.dist[j] = far
        x, y, yaw = self.at(self.last)[:3]
        self.end = far
        self.path.append((far, x, y, kept[3]+(yaw-kept[3]+math.pi) % (2*math.pi)-math.pi))
        self.path.sort(key=lambda p: p[0])
        self.marks = [p[0] for p in self.path]
        self.speed = self.slope(self.dist)
        self.accel = self.slope(self.speed)
        self.top = max(self.speed.values())
        self.free, self.gone, self.reacted, self.waited = True, False, False, 0  # free: on its recording
        self.s = self.v = 0.
        self.size = None

    def at(self, j):
        if j in self.rows:
            return self.rows[j]
        a, b = max(k for k in self.rows if k < j), min(k for k in self.rows if k > j)
        f = (self.t[j]-self.t[a])/(self.t[b]-self.t[a])
        p, q = self.rows[a], self.rows[b]
        return tuple(u+f*(v-u) for u, v in zip(p, q))

    def slope(self, values):
        out = {}
        for j in values:
            a, b = max(j-3, self.first), min(j+3, self.last)
            out[j] = (values[b]-values[a])/(self.t[b]-self.t[a]) if b > a else 0.
        return out

    def place(self, s):
        s = min(max(s, 0.), self.end)
        k = min(max(bisect_left(self.marks, s), 1), len(self.path)-1)
        p, q = self.path[k-1], self.path[k]
        f = min(max((s-p[0])/(q[0]-p[0]), 0.), 1.) if q[0]-p[0] > 1e-9 else 0.
        return p[1]+f*(q[1]-p[1]), p[2]+f*(q[2]-p[2]), p[3]+f*(q[3]-p[3])

    def now(self, j):
        """Distance, speed and box, or None where the vehicle is not there."""
        if self.free:
            return (self.dist[j], self.speed[j], self.at(j)) if self.first <= j <= self.last else None
        return None if self.gone else (self.s, self.v, (*self.place(self.s), *self.size))

    def plan(self, j):
        """Its recording at frame j, continued at constant speed."""
        k = min(j, self.last)
        return self.dist[k]+self.speed[k]*(self.t[j]-self.t[k]), self.speed[k]


def gap_to(car, s, size, other):
    """Distance the car can still travel on its path before its box touches the other one; None if it never does."""
    reach, radius = min(car.end-s, 100.), (math.hypot(*size)+math.hypot(*other[3:]))/2
    x, y, yaw = car.place(s)
    if math.hypot(x-other[0], y-other[1]) > reach+radius:
        return None
    shape = rectangle(*other)

    def hits(d):
        x, y, yaw = car.place(s+d)
        return math.hypot(x-other[0], y-other[1]) <= radius and rectangle(x, y, yaw, *size).intersects(shape)
    if hits(0.) and (other[0]-x)*math.cos(yaw)+(other[1]-y)*math.sin(yaw) <= 0:
        return None
    d = 0.
    while True:
        if hits(d):
            fine = max(0., d-1)
            while not hits(fine):
                fine += .05
            return min(fine, d)
        if d >= reach:
            return None
        d = min(d+1, reach)


def simulate(cars, trace, t, driver):
    """Boxes of every car at every frame: {(car, frame): box}; a car on its recording is there when recorded."""
    out = {}
    for j in range(61):
        state = [car.now(j) for car in cars]
        for k, car in enumerate(cars):
            if state[k] and (not car.free or j in car.rows):
                out[k, j] = state[k][2]
        if j == 60 or driver is None:
            continue
        headway, hardest, reaction = driver
        ego = ego_rectangle(*trace[j, :3])
        moves = []
        for k, car in enumerate(cars):
            if state[k] is None:
                continue
            s, v, box = state[k]
            z = 0.
            if car.end-s > .05:
                around = [(ego, trace[j, 3])]+[(state[m][2], state[m][1]) for m, other in enumerate(cars)
                                               if m != k and state[m] and not (car.free and other.free)]
                for other, pace in around:
                    gap = gap_to(car, s, box[3:], other)
                    if gap is not None:
                        along = pace*math.cos(other[2]-car.place(s+gap)[2])
                        want = S0+max(0., v*headway+v*(v-along)/(2*math.sqrt(A*B)))
                        z = max(z, want/max(gap, .1))
            moves.append((car, s, v, box, z))
        for car, s, v, box, z in moves:
            if car.free:
                needed = z > 1 and A*(1-z*z) < min(car.accel[j], 0.)-1.
                car.waited = car.waited+1 if needed else 0
                if not (needed and car.waited > reaction):
                    continue
                car.free, car.reacted, car.size = False, True, box[3:]
            goal, pace = car.plan(j)
            own = max(0., v*(v-pace)/(2*math.sqrt(A*B)))/max(goal-s, .05)
            acc = A*(1-(v/max(car.top, .5))**4-max(z, own)**2)
            dt = t[j+1]-t[j]
            v1 = max(0., v+min(max(acc, -hardest), A)*dt)
            goal, pace = car.plan(j+1)
            car.s, car.v = min(s+(v+v1)/2*dt, goal), v1
            past = j+1 > car.last
            if past and car.s >= car.end-1e-6:
                car.gone = True
            elif not past and z < 1 and goal-car.s < .1 and abs(v1-pace) < 1.:
                car.free = True
    return out


def clip(d, i, trace, driver):
    """Overlap (0 none, 1 ahead, 2 beside or behind), cars that reacted, and the boxes of all cars."""
    t = d["times"][i, 4:]
    rows = defaultdict(dict)
    for j in range(61):
        a, b = d["offsets"][i*65+4+j], d["offsets"][i*65+5+j]
        for r in d["boxes"][a:b]:
            rows[int(r[0])][j] = tuple(map(float, r[1:]))
    names = sorted(rows)
    cars = [Car(rows[n], t) for n in names]
    boxes = simulate(cars, trace, t, driver)
    side = 0
    for j in range(1, 61):
        k = min(int(t[j]/.1), 59)  # the ego trace has a state every 0.1 s, the recording its own times
        f = t[j]/.1-k
        ego = ego_rectangle(*(trace[k, :3]+f*(trace[k+1, :3]-trace[k, :3])))
        shape, c, s = rectangle(*ego), math.cos(ego[2]), math.sin(ego[2])
        touched = [box for (_, h), box in boxes.items() if h == j and math.hypot(box[0]-ego[0], box[1]-ego[1]) < 15
                   and rectangle(*box).intersects(shape)]
        if touched:
            side = 1 if any((b[0]-ego[0])*c+(b[1]-ego[1])*s > 0 for b in touched) else 2
            break
    return side, sum(car.reacted for car in cars), {(names[k], j): box for (k, j), box in boxes.items()}


def main(data, runs, dest, every=1):
    rows = []
    for folder in sorted(p for p in Path(runs).glob("*/*") if p.is_dir()):
        mode, system = folder.parts[-2:]
        for path in sorted(folder.glob("*.npz"))[::every]:
            with np.load(path) as z:
                saved = {k: z[k] for k in ("trace", "side", "overlap", "reacted", "T", "parent")}
            with np.load(Path(data)/str(saved["parent"][0])/"replay.npz") as z:
                d = {k: z[k] for k in ("boxes", "offsets", "times", "T")}
            assert (d["T"] == saved["T"]).all()
            result = [clip(d, i, saved["trace"][i], MODES[mode])[:2] for i in range(len(d["T"]))]
            side, reacted = (np.array(x) for x in zip(*result))
            rows.append([mode, system, saved["parent"][0], len(side), int((side > 0).sum()), int((saved["overlap"] > 0).sum()),
                         int((side != saved["side"]).sum()), int(reacted.sum()), int(saved["reacted"].sum())])
            print(*rows[-1], flush=True)
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mode", "system", "drive", "clips", "overlaps", "overlaps_saved", "clips_with_another_side", "reacting", "reacting_saved"])
        w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(*sys.argv[1:4], *map(int, sys.argv[4:]))
