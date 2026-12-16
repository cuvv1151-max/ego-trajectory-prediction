import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np

from experiments.v2_routes import drive_poses, logs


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


if __name__ == "__main__":
    unittest.main()
