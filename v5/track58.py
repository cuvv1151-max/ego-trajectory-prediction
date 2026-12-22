"""V5.8 multi-frame vehicle tracking with ego-motion compensation (design: v5/v58.md).

One tracker per scene runs online over the keyframes. Each frame gives the perceived vehicle centres in the
tracking frame and, when the arm has it, the ego displacement since the previous keyframe in the same frame:

    T  world frame, ego motion from the reference poses        (frames from world_frames)
    O  odometry frame, ego motion from LiDAR keyframe ICP      (frames from odometry_frames)
    N  each keyframe's own vehicle frame, no ego motion        (frames from vehicle_frames)

B, the frozen V4.5 two-keyframe association, is reproduced as tracks by chain_b for the same evaluation.
No annotation is read here.
"""
import math
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import linear_sum_assignment

FORWARD, LATERAL = 40.0, 2.0   # lead corridor, configs/default.yaml (as v4/lead45.py)
LEAD_COLS = (12, 13, 14, 15, 16, 19, 20)
B_GATE = 3.5                   # v4/lead45.py GATE


@dataclass(frozen=True)
class Params:
    sigma: float = 0.6        # detection position noise, m
    q: float = 4.0            # white-acceleration spectral density, m^2/s^3
    gate: float = 3.5         # association gate, m (prediction to detection)
    coast: int = 1            # missed frames a confirmed track survives
    output_coasted: bool = True   # also output confirmed tracks missed at t (at most one frame), predicted position
    raw_history: bool = False     # lead history: detections (predictions when missed) instead of filtered positions

    def as_dict(self):
        return asdict(self)


# Selected on part 08 by the v5/v58.md section 5 rule (results/v58_dev_grid.csv); frozen before any part-09 frame.
FROZEN = Params(sigma=1.0, q=4.0, gate=3.5, coast=2, output_coasted=True, raw_history=True)


# ---------- frames ----------

def rot2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def world_frames(tokens, ego, objects):
    """T and B: world coordinates. ego: token -> (xy, yaw, time); objects: token -> list of world xy."""
    out = []
    for k, t in enumerate(tokens):
        disp = None if k == 0 else ego[t][0] - ego[tokens[k - 1]][0]
        out.append(dict(token=t, time=ego[t][2], dets=np.asarray(objects.get(t, []), float).reshape(-1, 2),
                        disp=disp))
    return out


def to_vehicle(xy, pose):
    """World xy -> vehicle frame of a 2D pose (xy, yaw)."""
    return (np.asarray(xy, float).reshape(-1, 2) - pose[0]) @ rot2(pose[1])


def from_vehicle(xy, pose):
    return np.asarray(xy, float).reshape(-1, 2) @ rot2(pose[1]).T + pose[0]


def vehicle_frames(tokens, ego, objects):
    """N: each keyframe's detections in its own vehicle frame; no displacement (no ego motion)."""
    return [dict(token=t, time=ego[t][2], dets=to_vehicle(objects.get(t, []), ego[t]), disp=None) for t in tokens]


def odometry_frames(tokens, ego, objects, odo):
    """O: detections moved from the vehicle frame into the odometry frame with the ICP pose (xy, yaw) per token.
    The reference pose in ego is used only to undo the world convention of the stored detections."""
    out = []
    for k, t in enumerate(tokens):
        dets = from_vehicle(to_vehicle(objects.get(t, []), ego[t]), odo[t])
        disp = None if k == 0 else odo[t][0] - odo[tokens[k - 1]][0]
        out.append(dict(token=t, time=ego[t][2], dets=dets, disp=disp))
    return out


def compose(relative):
    """2D poses (xy, yaw) of each keyframe in the frame of the first one, from SE(3) relative poses (4x4) where
    relative[k] maps keyframe k+1 into keyframe k."""
    T = np.eye(4)
    poses = [(np.zeros(2), 0.0)]
    for R in relative:
        T = T @ np.asarray(R, float)
        poses.append((T[:2, 3].copy(), math.atan2(T[1, 0], T[0, 0])))
    return poses


# ---------- Kalman tracker ----------

class Tracker:
    def __init__(self, params):
        self.p = params
        self.tracks = []
        self.next_id = 0
        self.time = None
        self.hist = {}   # track id -> {token: (filtered xy, detection xy or prediction when missed)}

    def _predict(self, tr, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.p.q
        Q = q * np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2],
                          [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]])
        tr['x'] = F @ tr['x']
        tr['P'] = F @ tr['P'] @ F.T + Q

    def step(self, frame):
        """Advance to frame['time'] and associate frame['dets']. Returns the output tracks at this time."""
        dt = 0.0 if self.time is None else frame['time'] - self.time
        self.time = frame['time']
        dets, disp = frame['dets'], frame['disp']
        for tr in self.tracks:
            if tr['hits'] >= 2:
                self._predict(tr, dt)
        n, m = len(self.tracks), len(dets)
        cost = np.full((n, m), np.inf)
        for i, tr in enumerate(self.tracks):
            if not m:
                break
            if tr['hits'] >= 2:
                d = np.linalg.norm(dets - tr['x'][:2], axis=1)
            else:  # one hit, no velocity: static or co-moving hypothesis (v4/lead45.py associate)
                d = np.linalg.norm(dets - tr['x'][:2], axis=1)
                if disp is not None:
                    d = np.minimum(d, np.linalg.norm(dets - disp - tr['x'][:2], axis=1))
            cost[i] = np.where(d < self.p.gate, d, np.inf)
        pairs = []
        if n and m and np.isfinite(cost).any():
            big = 1e6
            r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
            pairs = [(i, j) for i, j in zip(r, c) if np.isfinite(cost[i, j])]
        hit_t, hit_d = {i for i, _ in pairs}, {j for _, j in pairs}
        s2 = self.p.sigma ** 2
        for i, j in pairs:
            tr, z = self.tracks[i], dets[j]
            if tr['hits'] == 1:  # second hit: two-point velocity
                v = (z - tr['x'][:2]) / max(dt, 1e-3)
                tr['x'] = np.r_[z, v]
                tr['P'] = np.diag([s2, s2, 2 * s2 / max(dt, 1e-3) ** 2, 2 * s2 / max(dt, 1e-3) ** 2])
            else:
                H = np.zeros((2, 4))
                H[0, 0] = H[1, 1] = 1
                S = H @ tr['P'] @ H.T + s2 * np.eye(2)
                K = tr['P'] @ H.T @ np.linalg.inv(S)
                tr['x'] = tr['x'] + K @ (z - H @ tr['x'])
                tr['P'] = (np.eye(4) - K @ H) @ tr['P']
            tr['hits'] += 1
            tr['misses'] = 0
            tr['raw'] = z.copy()
        keep = []
        for i, tr in enumerate(self.tracks):
            if i in hit_t:
                keep.append(tr)
                continue
            tr['misses'] += 1
            tr['raw'] = tr['x'][:2].copy()
            if tr['hits'] >= 2 and tr['misses'] <= self.p.coast:
                keep.append(tr)
        for j in range(m):
            if j not in hit_d:
                s = s2
                keep.append(dict(id=self.next_id, x=np.r_[dets[j], 0.0, 0.0], P=np.diag([s, s, 100.0, 100.0]),
                                 hits=1, misses=0, raw=dets[j].copy()))
                self.next_id += 1
        self.tracks = keep
        out = []
        for tr in self.tracks:
            self.hist.setdefault(tr['id'], {})[frame['token']] = (tr['x'][:2].copy(), tr['raw'].copy())
            if tr['hits'] >= 2 and (tr['misses'] == 0 or (self.p.output_coasted and tr['misses'] == 1)):
                out.append(dict(id=tr['id'], xy=tr['x'][:2].copy(), v=tr['x'][2:].copy(), raw=tr['raw'].copy(),
                                hit=tr['misses'] == 0, hits=tr['hits']))
        return out


def run_tracker(frames, params):
    """Online tracking over one scene. Returns ({token: [output dicts]}, {id: {token: (filtered, raw)}}).
    The history also holds each track's frames before confirmation, so a track confirmed at t has t-1 too."""
    trk = Tracker(params)
    out = {f['token']: trk.step(f) for f in frames}
    return out, trk.hist


# ---------- B: the V4.5 two-keyframe association as tracks ----------

def associate(q, disp, candidates, gate=B_GATE):
    """Index of the previous-keyframe detection matched by v4/lead45.py associate (same rule), or None."""
    best, pick = gate, None
    for j, o in enumerate(candidates):
        d = min(np.linalg.norm(o - q), np.linalg.norm(o - (q - disp)))
        if d < best:
            best, pick = d, j
    return pick


def chain_b(frames):
    """Each detection keeps the id of the previous-keyframe detection it associates with (nearer one wins when two
    claim the same); only associated detections are output, with the two-frame velocity.
    Returns (outputs, history) shaped like run_tracker."""
    out, prev, prev_ids, prev_t, nid, hist = {}, np.zeros((0, 2)), [], None, 0, {}
    for f in frames:
        dets = f['dets']
        ids, res = [None] * len(dets), []
        if prev_t is not None and len(prev):
            claims = {}
            for i, q in enumerate(dets):
                j = associate(q, f['disp'], prev)
                if j is not None:
                    d = min(np.linalg.norm(prev[j] - q), np.linalg.norm(prev[j] - (q - f['disp'])))
                    if j not in claims or d < claims[j][1]:
                        claims[j] = (i, d)
            for j, (i, _) in claims.items():
                ids[i] = prev_ids[j]
                dt = max(f['time'] - prev_t, 1e-3)
                res.append(dict(id=ids[i], xy=dets[i].copy(), v=(dets[i] - prev[j]) / dt, raw=dets[i].copy(),
                                hit=True, hits=2))
        for i in range(len(dets)):
            if ids[i] is None:
                ids[i] = nid
                nid += 1
            hist.setdefault(ids[i], {})[f['token']] = (dets[i].copy(), dets[i].copy())
        out[f['token']] = res
        prev, prev_ids, prev_t = dets, ids, f['time']
    return out, hist


# ---------- lead features from tracks (formulas of src/features/motion.py, as v4/lead45.py) ----------

def positions(hist, raw=False):
    """track id -> {token: position}: filtered positions, or detections (predictions when missed) if raw."""
    k = 1 if raw else 0
    return {i: {t: v[k] for t, v in h.items()} for i, h in hist.items()}


def lead_features(history, ego, outputs, hist, dt3):
    """The seven lead columns for one window from the tracker outputs (world frame). history: five sample tokens,
    oldest first; hist: positions(...) of the scene. Only tracks output at t are candidates; their history may
    include earlier frames (also the frame before confirmation). Returns (cols dict, lead world xy or None)."""
    t = history[-1]
    xy, a, time = ego[t]
    rot = rot2(a)
    cands = []
    for o in outputs.get(t, []):
        p = hist[o['id']][t]
        x, y = (np.asarray(p, float) - xy) @ rot
        if 0 < x < FORWARD and abs(y) < LATERAL:
            cands.append((x, y, o['id']))
    cols = dict.fromkeys(LEAD_COLS, 0.0)
    if not cands:
        return cols, None
    px, py, tid = min(cands)
    cols[12], cols[13], cols[14] = 1.0, float(px), float(py)
    chain = [np.asarray(hist[tid][t], float)]
    for k in range(len(history) - 2, -1, -1):
        p = hist[tid].get(history[k])
        if p is None:
            break
        chain.append(np.asarray(p, float))
    if len(chain) >= 2:
        rel = ((chain[0] - chain[1]) - (xy - ego[history[-2]][0])) @ rot / dt3
        cols[15], cols[16] = 1.0, float(rel[0])
    if len(chain) >= 3:
        times = np.array([ego[history[-1 - j]][2] - time for j in range(len(chain))])
        vx, vy = np.polyfit(times, np.array(chain), 1)[0]
        cols[19], cols[20] = 1.0, float(np.array([vx, vy]) @ [math.cos(a), math.sin(a)])
    return cols, chain[0]
