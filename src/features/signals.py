"""Conservative, route-independent traffic light association for Pittsburgh and Boston."""
from contextlib import closing
from pathlib import Path
import sqlite3
import numpy as np
from src.features.hdmap import decode, match, project, map_zone

COLORS = {"red":1, "green":2}


def consensus(states):
    if not states or any(s not in (1, 2) for s in states):
        return 0
    return states[0] if len(set(states)) == 1 else 0


def transition(history):
    # Missing or ambiguous samples interrupt the chain.
    last = history[-1]
    if not last:
        return False
    for value in history[-2::-1]:
        if not value:
            return False
        if value != last:
            return True
    return False


def read_stops(path, lines):
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        zone = map_zone(db)
        stops = {str(k):(set(map(int, lanes.split(","))), decode(blob, True, zone))
                 for k, lanes, blob in db.execute(
                     "select fid,lane_fids,geom from stop_polygons where stop_polygon_type_fid=2")}
        links = {}
        for k, lane, stop in db.execute(
                "select fid,exit_lane_fid,traffic_light_stop_line_fids from lane_connectors"):
            links.setdefault(lane, []).append((k, stop))
    result = {}
    for lane, exits in links.items():
        ids = {s for _, s in exits}
        if len(ids) != 1 or not next(iter(ids)):
            continue
        lanes, ring = stops[next(iter(ids))]
        assert lane in lanes
        center = ring[:-1].mean(0, keepdims=True)
        remaining = project(lines[lane], center)[-1][0]
        result[lane] = ([k for k, _ in exits], remaining)
    return result


class SignalContext:
    def __init__(self, path, layers, cache, d):
        self.layers = layers
        self.stops = read_stops(path, layers[0])
        # Some mapped exits lack a shared stop line. Only self.stops is queried.
        valid = {-k for k in layers[0] if k < 0}
        with np.load(cache) as z:
            np.testing.assert_array_equal(z["T"], d["T"])
            np.testing.assert_array_equal(z["times"], d["times"][:, [0,1,2,3,4,*range(9,60,5)]])
            assert set(z["connector"]) <= valid
            self.states = {}
            self.present = np.zeros(z["times"].shape, bool)
            for i, h, c, s in zip(z["episode"], z["frame"], z["connector"], z["status"]):
                key = (i, h, c)
                value = COLORS.get(s, 0)
                self.states[key] = value if self.states.get(key, value) == value else 0
                self.present[i, h] = True

    def features(self, pose, tick):
        if not 0 <= tick < 12 or len(pose) != len(self.present):
            raise ValueError("Expected one pose per episode at a decision tick")
        lines, areas, junctions, _ = self.layers
        road, geo, count, _ = match(pose[:, :2], pose[:, 2], lines, areas, junctions)
        # Columns: signalized approach, distance, red, green, recent change, missing, conflict.
        out = np.zeros((len(pose), 7), np.float32)
        for lane in set(road).intersection(self.stops):
            ids = np.flatnonzero((road == lane) & (count == 1) & (geo[:, 5] == 0))
            if not len(ids):
                continue
            exits, remaining = self.stops[lane]
            dist = project(lines[lane], pose[ids, :2])[-1] - remaining
            for i, gap in zip(ids, dist):
                if not 0 <= gap <= 40:
                    continue
                out[i, :2] = [1, gap]
                values = [[self.states.get((i, h, c), 0) for c in exits]
                          for h in range(tick, tick+5)]
                hist = [consensus(v) for v in values]
                if hist[-1]:
                    out[i, 1+hist[-1]] = 1
                    out[i, 4] = transition(hist)
                else:
                    out[i, 5 if 0 in values[-1] else 6] = 1
        return out
