"""V3.9a. Audit the cached, unmirrored inputs without loading future targets."""
import csv
import json
from types import SimpleNamespace

import numpy as np

from src.datasets.scene_context import lane_points
from v3.prepare import PARTS, ROOT, POOL, MANIFEST, digest, check_disjoint


def require(ok, name):
    if not ok:
        raise ValueError(name)


def links(vehicles, lines, ids, keys):
    """Count distinct lane keys with a point within 4 m and yaw difference <=60 deg."""
    valid = ids >= 0
    close = np.zeros(valid.shape, bool)
    aligned = np.zeros_like(close)
    for t in range(lines.shape[2]):
        x, y, c, s = lines[:,:,t].transpose(2,0,1)
        px, py, pc, ps = vehicles[:,:4].T
        inside = valid & ((x-px[:,None])**2+(y-py[:,None])**2 <= 16.)
        close |= inside
        aligned |= inside & (c*pc[:,None]+s*ps[:,None] >= .5)
    key = keys[ids.clip(min=0)]
    first = key[np.arange(len(key)),aligned.argmax(1)]
    return close.any(1), aligned.any(1), (aligned & (key!=first[:,None])).any(1)


def audit(z, table):
    require(str(z["segments_sha256"]) == str(table.sha256), "segment version")
    ids, flags, pose = z["segments"], z["lane_flags"], z["pose"]
    agents, mask, times = z["agents"], z["agent_mask"], z["times"]
    n = len(ids)
    require(n and ids.shape == (n,176) and flags.shape == (n,176,4)
            and agents.shape == (n,48,5,7) and mask.shape == (n,48)
            and times.shape == (n,5) and pose.shape == (n,3), "schema")
    require(np.array_equal(z["clip"],np.tile(np.arange(len(z["T"])),7))
            and np.array_equal(z["tick"],np.repeat(np.arange(0,31,5),len(z["T"])))
            and n==7*len(z["T"]), "row order")
    require(np.isfinite(pose).all() and np.isfinite(agents).all()
            and np.isfinite(times).all() and (np.diff(times,axis=1)>0).all()
            and np.allclose(times[:,-1],0), "history")
    present = agents[...,6]>.5
    require(np.array_equal(mask,present[:,:,-1]) and not present[~mask].any(), "mask")
    used = ids>=0
    require(ids.min()>=-1 and ids.max()<len(table.key), "segment indices")
    require(not flags[~used].any() and np.isin(flags,[0,1]).all()
            and not (flags[...,1] & flags[...,2]).any()
            and np.array_equal(flags[...,0][used],table.key[ids[used]]<0), "flags")
    counts = np.zeros(3,dtype=np.int64)
    for start in range(0,n,128):
        sl = slice(start,start+128)
        lines = lane_points(table,ids[sl],pose[sl])
        require(np.isfinite(lines).all(), "map coordinates")
        i,j = np.nonzero(mask[sl])
        for k in range(0,len(i),512):
            part = slice(k,k+512)
            r = i[part]
            counts += np.sum(links(agents[sl][r,j[part],-1],lines[r],ids[sl][r],table.key),axis=1)
    return dict(clips=len(z["T"]),rows=n,agents=mask.sum(),full_history=present.all(2).sum(),
                no_agents=(~mask.any(1)).sum(),agent_cap=mask.all(1).sum(),
                segments=used.sum(),no_map=(~used.any(1)).sum(),map_cap=used.all(1).sum(),
                route_rows=flags[:,:,3].any(1).sum(),red_rows=flags[:,:,1].any(1).sum(),
                green_rows=flags[:,:,2].any(1).sum(),near=counts[0],aligned=counts[1],multi=counts[2])


def main():
    reference = json.loads((ROOT/MANIFEST).read_bytes())["sha256"]
    parents, anchors, rows = set(), set(), []
    for part in PARTS + ("boston","singapore"):
        split = "dev" if part not in PARTS else ("train" if part in PARTS[:6] else "val")
        city = part if split=="dev" else ("pittsburgh" if part.startswith("pit") else "boston")
        sample, geometry = POOL/f"samples_{part}.npz", POOL/f"segments_{city}.npz"
        hashes = [digest(path) for path in (sample,geometry)]
        for path, sha in zip((sample,geometry),hashes):
            key = path.relative_to(ROOT).as_posix()
            if split!="dev" or key in reference:
                require(reference[key]==sha, key)
        with np.load(sample) as z, np.load(geometry) as geom:
            check_disjoint(parents,z["parent"],part)
            check_disjoint(anchors,z["T"],part)
            require(len(z["parent"])==len(z["T"])==len(set(z["T"])),part)
            metrics = audit(z,SimpleNamespace(**dict(geom)))
        rows.append(dict(split=split,city=city,part=part,**metrics,sample_sha=hashes[0],map_sha=hashes[1]))
        print(part,metrics["rows"],flush=True)
    with (ROOT/"results/v39a_inputs.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
