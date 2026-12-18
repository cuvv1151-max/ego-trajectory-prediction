"""Data-free publication, extraction and resume tests."""
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from tools import round9_ingest as ingest, round9_lock as lock


class LockTests(unittest.TestCase):
    def test_unpublished_stops_before_archive_access(self):
        with patch.object(lock, "run", side_effect=ValueError("Unpublished")) as guard, \
                patch.object(ingest.inv, "scan") as scan:
            with self.assertRaisesRegex(ValueError, "Unpublished"):
                ingest.run(Path("map"))
            guard.assert_called_once_with("public", Path("map"))
            scan.assert_not_called()

    def test_public_ancestry_required(self):
        with patch.object(lock, "published", return_value="tip"), \
                patch.object(lock, "git", side_effect=RuntimeError("unrelated")) as git:
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                lock.verify_public()
            git.assert_called_once_with("merge-base", "--is-ancestor", lock.BASE, "tip")

    def test_lock_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp, patch.object(lock, "ROOT", Path(tmp)), \
                patch.object(lock, "LOCK", "lock.json"), patch.object(lock, "build", return_value={}), \
                patch.object(lock, "read", return_value={"different": True}):
            f = Path(tmp)/"lock.json"
            f.write_bytes(b"original")
            with self.assertRaisesRegex(ValueError, "drift"):
                lock.run("create", None)
            self.assertEqual(f.read_bytes(), b"original")

    def test_clip_and_resume(self):
        name = "fixture_00001_00002.db"

        def fake_download(part, row):
            path = FOLDER/row["path"]  # injected by batch.bind
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    create table log(location,logfile);
                    insert into log values('las_vegas','fixture_00001_00002');
                    create table lidar_pc(scene_token,token,timestamp,ego_pose_token);
                    create table ego_pose(token,x,y,qw,qx,qy,qz);
                    create table category(token,name);
                    create table track(token,category_token);
                    create table lidar_box(track_token,x,y,yaw,length,width,lidar_pc_token);
                    create table traffic_light_status(lidar_pc_token,lane_connector_id,status);
                    insert into traffic_light_status values(X'14',3,'red');
                """)
                for i in range(81):
                    db.execute("insert into lidar_pc values(?,?,?,?)", (b"a",bytes([i]),i*100000,i))
                    db.execute("insert into ego_pose values(?,?,0,1,0,0,0)", (i,i))
                db.commit()
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            path.with_suffix(".db.json").write_text('{"sha256":"'+sha+'"}', encoding="ascii")

        with TemporaryDirectory() as tmp, patch.object(ingest, "OUT", Path(tmp)), \
                patch.object(ingest.batch, "download", fake_download), \
                patch.object(ingest, "match", return_value=(np.array([1]),)), \
                patch.object(ingest, "route_ahead", return_value=([9], 20.)), \
                patch.object(ingest.shutil, "disk_usage") as disk:
            disk.return_value.free = 20_000_000_000
            args = ("fixture", [({},dict(path=name))], (({}, {}, {}, {}), {}, None), "key")
            record = ingest.drive_cache(*args)
            self.assertEqual(record["clips"], 1)
            self.assertEqual(ingest.drive_cache(*args), record)
            self.assertFalse(list(Path(tmp).rglob("*.db")))
            signals = Path(tmp)/"fixture"/"signals.npz"
            with np.load(signals) as f:
                self.assertEqual(f["status"].tolist(), ["red"])
                self.assertEqual(f["frame"].tolist(), [4])
            signals.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "drift"):
                ingest.drive_cache(*args)
