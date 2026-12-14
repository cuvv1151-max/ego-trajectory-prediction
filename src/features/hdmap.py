"""Read Pittsburgh, Boston and Singapore GeoPackage line and simple polygon layers."""
from contextlib import closing
import sqlite3
import struct
import numpy as np
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree


def utm_north(points, zone):
    """WGS84 longitude/latitude to local UTM north."""
    lon, lat = np.deg2rad(points).T
    e2 = 0.0066943799901413165
    ep = e2 / (1 - e2)
    a = 6378137.0
    t = np.tan(lat)**2
    c = ep * np.cos(lat)**2
    u = (lon - np.deg2rad(6 * zone - 183)) * np.cos(lat)
    n = a / np.sqrt(1 - e2*np.sin(lat)**2)
    m = a * ((1-e2/4-3*e2**2/64-5*e2**3/256)*lat
             -(3*e2/8+3*e2**2/32+45*e2**3/1024)*np.sin(2*lat)
             +(15*e2**2/256+45*e2**3/1024)*np.sin(4*lat)
             -35*e2**3/3072*np.sin(6*lat))
    x = 500000 + .9996*n*(u+(1-t+c)*u**3/6+(5-18*t+t*t+72*c-58*ep)*u**5/120)
    y = .9996*(m+n*np.tan(lat)*(u*u/2+(5-t+9*c+4*c*c)*u**4/24
                              +(61-58*t+t*t+600*c-330*ep)*u**6/720))
    return np.column_stack([x,y])


def utm17(points):
    return utm_north(points, 17)


def map_zone(db):
    epsg = dict(db.execute("select key,value from meta"))["projectedCoordSystem"]
    return {"epsg:32617":17, "epsg:32619":19, "epsg:32648":48}[epsg]


def decode(blob, polygon=False, zone=17):
    if blob[:4]!=b"GP\x00\x03" or blob[40]!=1 or struct.unpack_from("<I",blob,4)[0]!=4326:
        raise ValueError("Unexpected GeoPackage geometry header")
    typ, count = struct.unpack_from("<II",blob,41)
    if polygon:
        if typ == 3 and count > 1:
            rings = []
            offset = 49
            for _ in range(count):
                size = struct.unpack_from("<I", blob, offset)[0]
                points = np.frombuffer(blob, "<f8", count=size*2, offset=offset+4).reshape(-1,2)
                rings.append(utm_north(points, zone))
                offset += 4 + 16*size
            assert offset == len(blob)
            return tuple(rings)
        if (typ,count)!=(3,1):
            raise ValueError("Expected a single exterior ring")
        count = struct.unpack_from("<I",blob,49)[0]
    elif typ!=2:
        raise ValueError("Expected LineString")
    pts = np.frombuffer(blob,"<f8",offset=53 if polygon else 49).reshape(-1,2)
    assert len(pts)==count
    return utm_north(pts, zone)


def read_map(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        zone = map_zone(db)
        lines = {lane or -conn:decode(g, zone=zone) for g,lane,conn in
                 db.execute("select geom,lane_fid,lane_connector_fid from baseline_paths")}
        areas = {lane:decode(g,True,zone) for lane,g in db.execute("select lane_fid,geom from lanes_polygons")}
        areas.update({-k:decode(g,True,zone) for k,g in db.execute(
            "select lane_connector_fid,geom from gen_lane_connectors_scaled_width_polygons")})
        junctions = [decode(g,True,zone) for g, in db.execute("select geom from intersections")]
        graph = {k:[] for k in lines}
        for k,l,r in db.execute("select fid,exit_lane_fid,entry_lane_fid from lane_connectors"):
            np.testing.assert_allclose(lines[l][-1],lines[-k][0],atol=.01,rtol=0)
            np.testing.assert_allclose(lines[-k][-1],lines[r][0],atol=.01,rtol=0)
            graph[l].append(-k)
            graph[-k].append(r)
    assert lines.keys()==areas.keys()
    return lines,areas,junctions,graph


def inside(tree, ring):
    if isinstance(ring, tuple):
        idx = inside(tree, ring[0])
        for hole in ring[1:]:
            idx = idx[~Polygon(hole).contains_points(tree.data[idx])]
        return idx
    lo,hi = ring.min(0),ring.max(0)
    idx = np.asarray(tree.query_ball_point((lo+hi)/2,np.linalg.norm(hi-lo)/2),dtype=int)
    return idx[Polygon(ring).contains_points(tree.data[idx])]


def project(line, xy):
    """Closest segment projection, local tangent, signed offset and curvature."""
    if isinstance(line, tuple):
        projections = [project(r, xy) for r in line]
        choice = np.argmin([p[0] for p in projections], axis=0)
        return tuple(np.choose(choice, values) for values in zip(*projections))
    line = line[np.r_[True,np.linalg.norm(np.diff(line,axis=0),axis=1)>1e-6]]
    delta = np.diff(line,axis=0)
    length = np.linalg.norm(delta,axis=1)
    s = np.r_[0,length.cumsum()]
    unit = delta/length[:,None]
    arcs = []
    for chunk in np.array_split(xy, max(1,(len(xy)*len(length)+199999)//200000)):
        rel = chunk[:,None,:]-line[:-1]
        t = np.clip(np.einsum("ijk,jk->ij",rel,unit),0,length)
        err = rel-t[:,:,None]*unit
        best = np.einsum("ijk,ijk->ij",err,err).argmin(1)
        arcs.append(s[best]+t[np.arange(len(chunk)),best])
    arc = np.concatenate(arcs)

    def pos(q):
        return np.column_stack([np.interp(q,s,col) for col in line.T])

    def tangent(q):
        v = pos(q+1.5)-pos(q-1.5)
        return np.arctan2(v[:,1],v[:,0])

    offset = xy-pos(arc)
    heading = tangent(arc)
    lat = np.cos(heading)*offset[:,1]-np.sin(heading)*offset[:,0]
    u,v = np.maximum(0,arc-4),np.minimum(s[-1],arc+4)
    curvature = np.angle(np.exp(1j*(tangent(v)-tangent(u))))/(v-u)
    return np.linalg.norm(offset,axis=1),lat,heading,curvature,s[-1]-arc


def match(xy, yaw, lines, areas, junctions):
    tree = cKDTree(xy)
    road = np.zeros(len(xy),int)
    features = np.zeros((len(xy),7))
    score = np.full(len(xy),np.inf)
    counts = np.zeros(len(xy),int)
    for ring in junctions:
        features[inside(tree,ring),5] = 1
    for k,ring in areas.items():
        i = inside(tree,ring)
        if not len(i):
            continue
        counts[i] += 1
        dist,lat,heading,curve,left = project(lines[k],xy[i])
        rel = np.angle(np.exp(1j*(heading-yaw[i])))
        cost = dist+np.abs(rel)
        take = (cost < score[i]) & (np.abs(rel)<np.pi/3)
        j = i[take]
        road[j],score[j] = k,cost[take]
        features[j,:5] = np.column_stack([np.ones(len(j)),lat[take],rel[take],
                                          curve[take],np.minimum(left[take],40)])
        features[j,6] = k<0
    return road,features,counts,tree


def reachable(graph, lines):
    # Include all exits, with no use of future route or candidate motion.
    lengths = {k:np.linalg.norm(np.diff(v,axis=0),axis=1).sum() for k,v in lines.items()}
    result = set()
    for start in graph:
        todo = [(start,0.)]
        best = {}
        while todo:
            k,d = todo.pop()
            if d>50 or d>=best.get(k,np.inf):
                continue
            best[k] = d
            result.add((start,k))
            todo.extend((v,d+(0 if k==start else lengths[k])) for v in graph[k])
    return result
