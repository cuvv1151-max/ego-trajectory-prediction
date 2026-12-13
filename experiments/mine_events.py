"""Mine non-overlapping Pittsburgh train anchors. Keep all identifiers local."""
import sys
from pathlib import Path
import numpy as np
from experiments.evaluate_multimodal import save
from experiments.mine_lights import remaining
from experiments.train_joint import OUT
from src.features.hdmap import read_map, match, project
from src.features.signals import read_stops, consensus, transition


def spaced(mask, parents, ts, priority=None):
    candidates = np.flatnonzero(mask)
    if priority is None:
        priority = np.zeros(len(mask))
    order = candidates[np.lexsort((ts[candidates], priority[candidates]))]
    kept, bins = [], {}
    for i in order:
        t, p = int(ts[i]), parents[i]
        b = t // 6000000
        if any((p, k) in bins and abs(t - bins[p, k]) < 6000000 for k in (b-1, b, b+1)):
            continue
        kept.append(i)
        bins[p, b] = t
    return np.array(sorted(kept), dtype=int)


def lead_departure(x, actors):
    # Match the current candidate to one of the same-ID histories in the cached top five.
    delta = np.linalg.norm(actors[:, :, -1, :2]*40 - x[:, None, 13:15], axis=2)
    lead = actors[np.arange(len(x)), delta.argmin(1)]
    ok = (x[:, 12] > 0) & (delta.min(1) < .01) & (lead[:, :, 4] > 0).all(1)
    vel = np.diff(lead[:, :, :2]*40, axis=1)/x[:, 8:12, None]
    return ok & (np.linalg.norm(vel[:, :2], axis=2).max(1) < .5) & (vel[:, -1, 0] > .5)


def mine(path):
    with np.load(OUT / "train.npz") as z:
        tokens = z["T"]
        index = np.flatnonzero(np.isin(z["parent"], remaining()))
        p, scene, x, y, actors = [z[k][index] for k in ("parent", "S", "X", "Y", "A")]
    assert len(set(p)) == 88
    with np.load(OUT / "poses_train.npz") as z:
        np.testing.assert_array_equal(tokens, z["T"])
        poses = z["poses"][index]
    with np.load(OUT / "map_train.npz") as z:
        np.testing.assert_array_equal(tokens, z["T"])
        removed = z["state"][index] == 1
    ts = np.zeros(len(tokens), np.int64)
    states = {}
    for shard in (0, 1):
        with np.load(OUT / f"mined_lights_{shard}.npz") as z:
            np.testing.assert_array_equal(tokens[z["idx"]], z["T"])
            ts[z["idx"]] = z["ts"]
            for i, c, value in z["lights"]:
                key = (i, c)
                states[key] = value if states.get(key, value) == value else 0
    np.testing.assert_array_equal(np.flatnonzero(ts), index)
    ts = ts[index]
    layers = read_map(path)
    road, geo, count, _ = match(poses[:, :2], poses[:, 2], *layers[:3])
    stops = read_stops(path, layers[0])
    feat = np.zeros((len(x), 7), np.float32)
    for lane, (exits, remaining_m) in stops.items():
        ids = np.flatnonzero((road == lane) & (count == 1) & (geo[:, 5] == 0))
        if not len(ids):
            continue
        gap = project(layers[0][lane], poses[ids, :2])[-1] - remaining_m
        for i, dist in zip(ids, gap):
            if not 0 <= dist <= 40:
                continue
            feat[i, :2] = [1, dist]
            history = []
            for h in range(i, max(i-5, -1), -1):
                if scene[h] != scene[i] or (h < i and not 350000 <= ts[h+1]-ts[h] <= 650000):
                    break
                history.append(consensus([states.get((index[h], c), 0) for c in exits]))
            if history[0]:
                feat[i, 1+history[0]] = 1
                feat[i, 4] = transition(history[::-1])
    speed = np.linalg.norm(x[:, 6:8], axis=1)/x[:, 11]
    peak = np.linalg.norm(y, axis=2).max(1)
    end = np.linalg.norm(y[:, -1]-y[:, -2], axis=1)/.5
    low = speed < .5
    start = low & (peak >= 2)
    hold = low & (peak <= .5)
    creep = low & (peak > .5) & (peak < 2)
    red, green, change = [feat[:, j] > 0 for j in (2, 3, 4)]
    signal_start = start & green & change
    follow = start & ~removed & lead_departure(x, actors)
    near = (geo[:, 5] > 0) | (feat[:, 0] > 0)
    brake = red & (speed > 1) & (end < .5)
    flags = dict(red_to_green=green & change, green_start=signal_start,
                 lead_start=follow, red_stop=brake, junction_creep=creep & near,
                 green_low=green & low, red_hold=red & hold, start=start, hold=hold, creep=creep)
    priority = np.select([signal_start, follow, brake, creep & near, green & low, start, creep],
                         np.arange(7), default=7)
    ids = spaced(low | brake, p, ts, priority)
    rows = []
    for key, mask in flags.items():
        separate = spaced(mask, p, ts)
        keep = ids[mask[ids]]
        rows.append([key, mask.sum(), len(separate), len(keep), len(set(p[keep]))])
        print(rows[-1], flush=True)
    save("mining_counts", "category raw independently_spaced selected drives", rows)
    np.savez(OUT / "mined_events.npz", idx=index[ids], T=tokens[index[ids]], parent=p[ids],
             ts=ts[ids], lights=feat[ids], **{k:v[ids] for k,v in flags.items()})
    print("total windows / selected / drives", len(index), len(ids), len(set(p[ids])))


if __name__ == "__main__":
    mine(Path(sys.argv[1]))
