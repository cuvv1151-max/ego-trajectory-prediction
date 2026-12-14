import contextlib
import io
import unittest
from pathlib import Path
import sqlite3
import tempfile
from unittest.mock import patch
import zipfile

import numpy as np

from experiments import prepare_signals


class HoldoutTests(unittest.TestCase):
    def test_split_collisions(self):
        try:
            from experiments.holdout import check_partition
        except ImportError as exc:
            self.skipTest(str(exc))
        for key in ("parent", "S", "T"):
            seen = {k:set() for k in ("parent", "S", "T")}
            check_partition({k:["a"] for k in seen}, seen)
            with self.assertRaises(ValueError):
                check_partition({k:["a" if key == k else "b"] for k in seen}, seen)

    def test_readonly_directory_matches_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dbfile = root / "drive_1_2.db"
            db = sqlite3.connect(dbfile)
            db.execute("create table lidar_pc(token blob, scene_token blob, timestamp integer)")
            db.execute("create table traffic_light_status(lidar_pc_token blob, lane_connector_id integer, status text)")
            for i in range(65):
                db.execute("insert into lidar_pc values(?,?,?)", (bytes([i]), b"s", i * 100000))
                db.execute("insert into traffic_light_status values(?,1,'green')", (bytes([i]),))
            db.commit()
            db.close()
            original = dbfile.read_bytes()
            np.savez(root / "ppo_test.npz", T=["04"], parent=["drive"],
                     times=(np.arange(65)[None, :] - 4) / 10)
            archive = root / "logs.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.write(dbfile, "sub/" + dbfile.name)
            with patch.object(prepare_signals, "ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                prepare_signals.extract(root, "test")
                with np.load(root / "signals_test.npz") as data:
                    local = dict(data)
                self.assertEqual(len(local["frame"]), 16)
                self.assertEqual(original, dbfile.read_bytes())
                if hasattr(sqlite3.Connection, "deserialize"):
                    prepare_signals.extract(archive, "test")
                    with np.load(root / "signals_test.npz") as data:
                        for key in local:
                            np.testing.assert_array_equal(local[key], data[key])
