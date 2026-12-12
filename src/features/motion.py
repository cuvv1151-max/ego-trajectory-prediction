import math
import numpy as np
from src.features.interaction import candidates_at
from src.models.constant_velocity import extrapolate


def features(samples, poses, objects):
    X, Y, B, M, S, T = [], [], [], [], [], []
    for scene, records in sorted(samples.items()):
        ids = [s for _, s in sorted(records)]
        xy = np.array([poses[s][0] for s in ids])
        times = np.array([poses[s][2] for s in ids]) / 1e6
        for i in range(4, len(ids) - 6):
            dt = np.diff(times[i - 4 : i + 7])
            if dt.min() < 0.35 or dt.max() > 0.65:
                continue
            a = poses[ids[i]][1]
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            traj = (xy[i - 4 : i + 7] - xy[i]) @ rot
            hist, future = traj[:5], traj[5:]
            base = extrapolate(hist, dt[3], times[i + 1 : i + 7] - times[i])
            candidates = candidates_at(objects[ids[i]], xy[i], rot)
            lead = np.zeros(6)
            if candidates:
                px, py, key = min(candidates)
                lead[:3] = [1, px, py]
                prev = objects[ids[i - 1]].get(key)
                if prev is not None:
                    lead[3:] = [
                        1,
                        *(
                            (
                                (np.array(objects[ids[i]][key]) - prev)
                                - (xy[i] - xy[i - 1])
                            )
                            @ rot
                            / dt[3]
                        ),
                    ]
            speed = np.linalg.norm(hist[-2]) / dt[3]
            end_speed = np.linalg.norm(future[-1] - future[-2]) / dt[-1]
            M.append(
                [
                    True,
                    bool(candidates),
                    bool(candidates) and speed - end_speed > 1,
                    speed > 1 and end_speed < 0.5,
                    abs(future[-1, 1]) > 2,
                    abs(future[-1, 1]) < 0.5,
                ]
            )
            X.append(np.r_[hist[:-1].ravel(), dt[:4], lead])
            Y.append(future)
            B.append(base)
            S.append(scene)
            T.append(ids[i])
    X, Y, B, S = map(np.array, (X, Y, B, S))
    # Fit recent motion from consecutive observations only.
    prev = {}
    for records in samples.values():
        tokens = [s for _, s in sorted(records)]
        prev.update(zip(tokens[1:], tokens[:-1]))

    lead_ids = [""] * len(X)
    extra = np.zeros((len(X), 6))
    for i, s in enumerate(T):
        history = [s]
        for _ in range(4):
            history.append(prev[history[-1]])
        history.reverse()
        ego, angle, time = poses[s]
        forward = [np.cos(angle), np.sin(angle)]
        t = np.array([(poses[k][2] - time) / 1e6 for k in history])
        longitudinal = (np.array([poses[k][0] for k in history]) - ego) @ forward
        quadratic, velocity, _ = np.polyfit(t, longitudinal, 2)
        extra[i, :2] = [velocity, 2 * quadratic]
        if not X[i, 12]:
            continue
        _, _, key = min(
            candidates_at(
                objects[s],
                np.asarray(ego),
                np.array([[forward[0], -forward[1]], [forward[1], forward[0]]]),
            )
        )
        lead_ids[i] = key
        for j, k in enumerate(history[::-1]):
            if key not in objects[k]:
                break
        count = j if key not in objects[k] else j + 1
        if count >= 3:
            points = np.array([objects[k][key] for k in history[-count:]])
            vx, vy = np.polyfit(t[-count:], points, 1)[0]
            extra[i, 2:] = [1, np.array([vx, vy]) @ forward, np.hypot(vx, vy), count]

    return dict(
        X=np.column_stack((X[:, :17], extra[:, :4])),
        Y=Y,
        B=B,
        dec=np.array(M)[:, 2],
        S=S,
        T=np.array(T),
        lead=np.array(lead_ids),
    )
