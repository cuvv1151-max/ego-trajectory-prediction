"""Map evidence computed only from the four forecasts and current pose."""
import sys
from pathlib import Path
import numpy as np
from experiments.evaluate_multimodal import outside
from experiments.train_joint import OUT, SEEDS
from src.features.hdmap import read_map, match, project


def map_features(pred, poses, layers):
    lines, areas, junctions, _ = layers
    off = outside(pred, poses, list(areas.values())+junctions)
    c,s = np.cos(poses[:,2]), np.sin(poses[:,2])
    rot = np.stack([c,-s,s,c],1).reshape(-1,2,2)
    end = np.einsum("nij,nkj->nki",rot,pred[:,:,-1])+poses[:,None,:2]
    v = pred[:,:,-1]-pred[:,:,-2]
    moving = np.linalg.norm(v,axis=2)>.15
    yaw = poses[:,None,2]+np.where(moving,np.arctan2(v[:,:,1],v[:,:,0]),0)
    xy = end.reshape(-1,2)
    road,f,_,_ = match(xy,yaw.ravel(),lines,areas,junctions)
    clearance = np.zeros(len(xy))
    for k in np.unique(road[road!=0]):
        idx = np.flatnonzero(road==k)
        clearance[idx] = project(areas[k],xy[idx])[0]
    extra = np.stack([road!=0,abs(f[:,1]),abs(f[:,2]),clearance,f[:,5]],1)
    return np.concatenate([off[:,:,None],extra.reshape(*off.shape,5)],2).astype("f")


def main(path):
    layers = read_map(path)
    with np.load(OUT/"poses_dev.npz") as z:
        poses,ids = z["poses"],z["T"]
    for seed in SEEDS:
        with np.load(OUT/f"multi_dev_{seed}.npz") as z:
            np.testing.assert_array_equal(z["T"],ids)
            data = map_features(z["pred"],poses,layers)
        assert np.isfinite(data).all()
        np.savez(OUT/f"rank_map_{seed}.npz",T=ids,features=data)
        print(seed,data.mean((0,1)),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
