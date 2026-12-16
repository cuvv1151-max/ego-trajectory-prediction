import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np

import experiments.v2_routes as v2_routes
from experiments.v2_routes import drive_poses, logs
from tests.test_route import GRAPH, GROUPS, LINES


def log_bytes(rows):
    """A minimal nuPlan log: lidar_pc rows joined to ego_pose rows. rows: (token, time, x, y, yaw)."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table lidar_pc (scene_token blob, token blob, timestamp int, ego_pose_token blob)")
        db.execute("create table ego_pose (token blob, x real, y real, qw real, qx real, qy real, qz real)")
        for token, t, x, y, yaw in rows:
            pose = bytes.fromhex(token)[::-1]
            db.execute("insert into lidar_pc values (?, ?, ?, ?)", (b"s", bytes.fromhex(token), t, pose))
            db.execute("insert into ego_pose values (?, ?, ?, ?, 0, 0, ?)", (pose, x, y, np.cos(yaw/2), np.sin(yaw/2)))
        db.commit()
        return db.serialize()


class Logs(unittest.TestCase):
    def test_only_the_named_drives_are_read_and_chunks_are_merged(self):
        drive = "2021.06.01.10.00.00_veh-1"
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d)/"logs.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(f"data/{drive}_00100_00200.db", log_bytes([("0b", 2_000_000, 1., 0., .1), ("0c", 3_000_000, 2., 0., .2)]))
                z.writestr(f"data/{drive}_00001_00099.db", log_bytes([("0a", 1_000_000, 0., 0., 0.), ("0b", 2_000_000, 1., 0., .1)]))
                z.writestr("data/2021.06.02.10.00.00_veh-2_00001_00099.db", b"not a database")
            found = logs([archive], {drive})
            self.assertEqual([name for _, name, _ in found],
                             [f"data/{drive}_00001_00099.db", f"data/{drive}_00100_00200.db"])
            times, row, poses = drive_poses([read for _, _, read in found])
        self.assertEqual(times.tolist(), [1_000_000, 2_000_000, 3_000_000])  # sorted, duplicate dropped
        self.assertEqual(row, {"0a": 0, "0b": 1, "0c": 2})
        np.testing.assert_allclose(poses, [[0, 0, 0], [1, 0, .1], [2, 0, .2]], atol=1e-12)

    def test_missing_drive_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            archive = Path(d)/"logs.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("data/2021.06.01.10.00.00_veh-1_00001_00099.db", b"")
            with self.assertRaises(SystemExit):
                logs([archive], {"2021.06.01.10.00.00_veh-1", "2021.06.03.10.00.00_veh-3"})


class Main(unittest.TestCase):
    """The whole script on one synthetic drive, with the map and data loaders replaced."""

    def test_writes_the_route_of_a_training_part(self):
        drive = "2021.06.01.10.00.00_veh-1"
        rows = [(f"{j:04x}", 1_000_000 + 50_000*j, 0., float(j), np.pi/2) for j in range(300)]
        clip = np.zeros((1, 65, 3))
        clip[0, 4] = [0., 10., np.pi/2]
        d = dict(T=np.array(["000a"]), parent=np.array([drive]), poses=clip)
        saved = {}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder/"results").mkdir()
            replaced = dict(check_map=lambda *a: None, load=lambda name: d, read_groups=lambda path: GROUPS,
                            read_map=lambda path: (LINES, None, None, GRAPH), REPO=folder,
                            routes_path=lambda name: folder/f"routes_{name}.npz",
                            logs=lambda sources, drives: [(drive, "log.db", lambda: log_bytes(rows))])
            original = {k: getattr(v2_routes, k) for k in replaced}
            try:
                for k, v in replaced.items():
                    setattr(v2_routes, k, v)
                v2_routes.main("map.gpkg", "train0", "archive.zip")
            finally:
                for k, v in original.items():
                    setattr(v2_routes, k, v)
            with np.load(folder/"routes_train0.npz") as z:
                saved = {k: z[k] for k in z}
            self.assertTrue((folder/"results"/"v2_routes_train0.json").exists())
        self.assertEqual(saved["roadblocks"].tolist(), [10, -70, 40])
        self.assertEqual(saved["offsets"].tolist(), [0, 3])


if __name__ == "__main__":
    unittest.main()
