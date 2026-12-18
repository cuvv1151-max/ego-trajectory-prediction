"""Read-only Round 9 GeoPackage adapter. Keep the frozen readers unchanged."""
import hashlib
import json
from pathlib import Path
import sys
from types import FunctionType

from src.features import hdmap, signals
from src.datasets.route import read_groups


def vegas_zone(db):
    meta = dict(db.execute("select key,value from meta"))
    if (meta.get("projectedCoordSystem"), meta.get("geographicCoordSystem")) != ("epsg:32611", "epsg:4326"):
        raise ValueError("Expected Las Vegas WGS84 / UTM 11N")
    return 11


def with_zone(reader):
    """Bind the same reader to a private namespace without mutating shared modules."""
    return FunctionType(reader.__code__, dict(reader.__globals__, map_zone=vegas_zone),
                        reader.__name__, reader.__defaults__, reader.__closure__)


read_map = with_zone(hdmap.read_map)

def shared_stop(ids):
    values = set(ids)
    if len(values) != 1:
        return None
    value = values.pop()
    return value if value and "," not in value else None


def read_stops(path, lines, audit=None):
    """Match the frozen single-stop rule. Multiple IDs give no unique shared line."""
    from contextlib import closing
    import sqlite3
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        zone = vegas_zone(db)
        stops = {str(k): (set(map(int, lanes.split(","))), hdmap.decode(blob, True, zone))
                 for k, lanes, blob in db.execute(
                     "select fid,lane_fids,geom from stop_polygons where stop_polygon_type_fid=2")}
        links = {}
        for k, lane, stop in db.execute(
                "select fid,exit_lane_fid,traffic_light_stop_line_fids from lane_connectors"):
            links.setdefault(lane, []).append((k, stop))
    result = {}
    for lane, exits in links.items():
        key = shared_stop(s for _, s in exits)
        if key is None:
            continue
        lanes, ring = stops[key]
        if lane not in lanes:
            raise ValueError("Inconsistent stop association")
        remaining = signals.project(lines[lane], ring[:-1].mean(0, keepdims=True))[-1][0]
        result[lane] = ([k for k, _ in exits], remaining)
    if audit is not None:
        audit["multi_id_lanes"] = sum(any("," in (v or "") for _, v in e) for e in links.values())
    return result


class VegasSignalContext(signals.SignalContext):
    """Use the original feature computation with the Vegas stop lookup."""
    init = signals.SignalContext.__init__
    __init__ = FunctionType(init.__code__, dict(init.__globals__, read_stops=read_stops),
                            init.__name__, init.__defaults__, init.__closure__)
    del init


def check(path):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    lines, areas, junctions, graph = read_map(path)
    groups = read_groups(path)
    audit = {}
    stops = read_stops(path, lines, audit)
    if not stops or not junctions or set(lines) != set(areas) or set(lines) - set(groups):
        raise ValueError("Incomplete map coverage")
    return dict(sha256=sha, projection="epsg:32611", version=path.parent.name,
                lanes=sum(k > 0 for k in lines), connectors=sum(k < 0 for k in lines),
                polygons=len(areas), intersections=len(junctions), edges=sum(map(len, graph.values())),
                groups=len(set(groups.values())), signal_lanes=len(stops), **audit)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
