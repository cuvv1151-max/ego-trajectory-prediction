"""Generate static map inputs using current-frame positions only."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from src.features.hdmap import read_map, reachable, match, inside


def filter_lead(x, poses, road, features, counts, areas, junctions, linked):
    # -1 abstain, 0 connected, 1 disconnected. Never infer direction from a box alone.
    state = np.full(len(x),-1,dtype=np.int8)
    ids = np.flatnonzero((x[:,12]>0)&(road>0)&(counts==1)&(features[:,5]==0))
    if not len(ids):
        return state
    yaw = poses[ids,2]
    c,s = np.cos(yaw),np.sin(yaw)
    dx,dy = x[ids,13:15].T
    world = poses[ids,:2] + np.column_stack([c*dx-s*dy,s*dx+c*dy])
    tree = cKDTree(world)
    seen = np.zeros(len(ids),int)
    lane = np.zeros(len(ids),int)
    for k,ring in areas.items():
        j = inside(tree,ring)
        seen[j] += 1
        lane[j] = k
    for ring in junctions:
        seen[inside(tree,ring)] = 0
    for i in np.flatnonzero((seen==1)&(lane>0)):
        state[ids[i]] = int((road[ids[i]],lane[i]) not in linked)
    return state


def prepare(path,part):
    folder = Path("artifacts/joint")
    lines,areas,junctions,graph = read_map(path)
    with np.load(folder/(part+".npz")) as z, np.load(folder/("poses_"+part+".npz")) as p:
        np.testing.assert_array_equal(z["T"],p["T"])
        poses,x,keys = p["poses"],z["X"],z["T"]
    road,f,count,_ = match(poses[:,:2],poses[:,2],lines,areas,junctions)
    state = filter_lead(x,poses,road,f,count,areas,junctions,reachable(graph,lines))
    valid = road!=0
    print(part,len(f),"match",valid.sum(),"junction",f[:,5].sum(),"connector",f[:,6].sum(),
          "lead",x[:,12].sum(),"linked",(state==0).sum(),"removed",(state==1).sum(),
          "median abs offset,angle deg",np.median(abs(f[valid,1])),
          np.rad2deg(np.median(abs(f[valid,2]))),flush=True)
    if not np.isfinite(f).all() or valid.mean()<.5:
        raise ValueError("Check coordinate alignment")
    np.savez(folder/("map_"+part+".npz"),T=keys,F=f.astype("f"),road=road,state=state)


if __name__ == "__main__":
    for part in sys.argv[2:]:
        if part not in ("train","dev"):
            raise ValueError(part)
        prepare(Path(sys.argv[1]),part)
