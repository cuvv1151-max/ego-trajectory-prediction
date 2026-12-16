import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import v2_data, v2_pittsburgh
from experiments.prepare_signals import FRAMES
from src.datasets.scene_context import Lights

DRIVE = "2021.06.03.12.00.00_veh-26"


def database(path, location=v2_pittsburgh.LOCATION, seconds=10.):
    """One scene with lidar frames at 20 Hz, an ego driving along x at 5 m/s, one car ahead, one
    pedestrian, and a green light on connector 7 at every frame."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            create table log(location text, logfile text);
            create table lidar_pc(token blob, scene_token blob, timestamp integer, ego_pose_token blob);
            create table ego_pose(token blob, x real, y real, qw real, qx real, qy real, qz real);
            create table category(token blob, name text);
            create table track(token blob, category_token blob);
            create table lidar_box(lidar_pc_token blob, track_token blob, x real, y real, yaw real, length real, width real);
            create table traffic_light_status(lidar_pc_token blob, lane_connector_id integer, status text);""")
        db.execute("insert into log values (?, ?)", (location, path.stem))
        db.executemany("insert into category values (?, ?)", [(b"c1", "vehicle"), (b"c2", "pedestrian")])
        db.executemany("insert into track values (?, ?)", [(b"car", b"c1"), (b"walker", b"c2")])
        for i in range(int(seconds*20)):
            token, t = i.to_bytes(4, "big"), 1_600_000_000_000_000 + i*50_000
            db.execute("insert into lidar_pc values (?, ?, ?, ?)", (token, b"scene1", t, b"e" + token))
            db.execute("insert into ego_pose values (?, ?, ?, 1, 0, 0, 0)", (b"e" + token, 5*i*.05, 2.))
            db.execute("insert into lidar_box values (?, ?, ?, 2, 0, 4.5, 1.8)", (token, b"car", 5*i*.05 + 20))
            db.execute("insert into lidar_box values (?, ?, 1, 1, 0, .5, .5)", (token, b"walker"))
            db.execute("insert into traffic_light_status values (?, 7, 'green')", (token,))
            db.execute("insert into traffic_light_status values (?, null, 'red')", (token,))
        db.commit()


class Parts(unittest.TestCase):
    def test_parts_are_fixed_and_disjoint(self):
        drives = [f"drive{i:03d}" for i in range(112)]
        parts = v2_pittsburgh.assign_parts(drives)
        self.assertEqual(parts, v2_pittsburgh.assign_parts(list(reversed(drives))))
        self.assertEqual([len(p) for p in parts.values()], [28]*4)
        self.assertEqual(sorted(sum(parts.values(), [])), drives)
        with self.assertRaises(SystemExit):
            v2_pittsburgh.assign_parts(drives[:100])

    def test_sets_and_maps(self):
        self.assertEqual([v2_data.city(n) for n in ("pit0", "pit3", "train1", "singapore")],
                         ["pittsburgh", "pittsburgh", "boston", "singapore"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"map.gpkg"
            with closing(sqlite3.connect(path)) as db:
                db.execute("create table meta(key text, value text)")
                db.execute("insert into meta values ('projectedCoordSystem', 'epsg:32617')")
                db.commit()
            v2_data.check_map(path, "pittsburgh")
            with self.assertRaises(SystemExit):
                v2_data.check_map(path, "boston")


class Prepare(unittest.TestCase):
    def test_part_from_an_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp/f"{DRIVE}_00001_00500.db"
            database(log)
            other = tmp/"2021.06.04.12.00.00_veh-27_00001_00500.db"
            database(other)
            archive = tmp/"pittsburgh.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.write(log, f"data/{log.name}")
                z.write(other, f"data/{other.name}")
            artifacts = tmp/"artifacts"
            (artifacts/"joint").mkdir(parents=True)
            for file in (artifacts/"joint"/"dev.npz", artifacts/"joint"/"test.npz", artifacts/"pittsburgh.npz"):
                np.savez(file, T=np.array(["ffff"]), S=np.array(["eeee"]))
            with mock.patch.object(v2_pittsburgh, "v1_training_drives", lambda a: [DRIVE]), \
                    mock.patch.object(v2_pittsburgh, "assign_parts", lambda drives: dict(pit0=drives)):
                v2_pittsburgh.prepare("pit0", archive, artifacts, tmp/"v2", tmp)
                v2_pittsburgh.prepare("pit0", archive, artifacts, tmp/"v2", tmp)  # finished parts are skipped
            d = v2_pittsburgh.load("pit0", tmp/"v2")
            record = json.loads((tmp/"v2_pittsburgh_pit0.json").read_text())
            plan = json.loads((tmp/"v2"/"pit0"/"plan.json").read_text())
            with np.load(tmp/"v2"/"pit0"/"signals.npz") as z:
                lights = Lights.load(tmp/"v2"/"pit0"/"signals.npz", d)
                times = z["times"]
        self.assertEqual(plan["drives"], [DRIVE])
        self.assertEqual(len(d["T"]), 1)
        self.assertEqual(d["poses"].shape, (1, 65, 3))
        np.testing.assert_allclose(d["times"][0, :5], [-2, -1.5, -1, -.5, 0])
        np.testing.assert_allclose(np.diff(d["times"][0, 4:]), .1)
        np.testing.assert_allclose(d["poses"][0, 4], [5*2., 2., 0.])
        self.assertEqual(len(d["offsets"]), 1 + 65)
        self.assertEqual(len(d["boxes"]), 65)  # the car in every frame, never the pedestrian
        np.testing.assert_allclose(d["boxes"][:, 1] - d["poses"][0, :, 0], 20.)
        self.assertEqual(record["signal_rows"], len(FRAMES))
        self.assertEqual(lights.at(0, 4, 7), 2)
        np.testing.assert_allclose(times[0], d["times"][0, FRAMES])
        self.assertEqual(d["parent"].tolist(), [DRIVE])

    def test_other_cities_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"x.db"
            database(path, location="us-ma-boston")
            clips = {k: [] for k in ("poses", "times", "tokens", "scenes", "drives", "boxes", "signals")}
            clips["offsets"] = [0]
            with closing(sqlite3.connect(path)) as db, self.assertRaises(AssertionError):
                v2_pittsburgh.read_log(db, DRIVE, clips)


if __name__ == "__main__":
    unittest.main()
