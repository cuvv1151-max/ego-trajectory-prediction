"""Recover only t0 poses, keyed by the cached lidar_pc tokens."""
import json
from pathlib import Path
import sqlite3
import sys
from contextlib import closing
import zipfile
import re
import numpy as np


def main(archive, root):
    split = json.loads((root / "split.json").read_text())
    with zipfile.ZipFile(archive) as z:
        files = {Path(k).stem:k for k in z.namelist() if k.endswith(".db")}
        for part in ("dev", "train"):
            names = sorted(n for n in files if split.get(re.sub(r"_\d+_\d+$","",n)) == part)
            arrays, tokens = [], []
            for i,n in enumerate(names):
                with np.load(root / "logs" / (n+".npz")) as f:
                    ids = f["T"]
                with closing(sqlite3.connect(":memory:")) as db:
                    db.deserialize(z.read(files[n]))
                    db.execute("pragma query_only=ON")
                    query = ("select e.x,e.y,e.qw,e.qx,e.qy,e.qz from lidar_pc l "
                             "join ego_pose e on l.ego_pose_token=e.token where l.token=?")
                    rows = [db.execute(query,(bytes.fromhex(t),)).fetchone() for t in ids]
                x,y,w,qx,qy,qz = np.array(rows).T
                yaw = np.arctan2(2*(w*qz+qx*qy),1-2*(qy*qy+qz*qz))
                arrays.append(np.column_stack((x,y,yaw)))
                tokens.append(ids)
                if i%200==0:
                    print(part,i,flush=True)
            poses = np.concatenate(arrays)
            keys = np.concatenate(tokens)
            with np.load(root / (part+".npz")) as data:
                np.testing.assert_array_equal(keys,data["T"])
            assert np.isfinite(poses).all()
            np.savez(root / ("poses_"+part+".npz"),poses=poses,T=keys)
            print(part,poses.shape,flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path("artifacts/joint"))
