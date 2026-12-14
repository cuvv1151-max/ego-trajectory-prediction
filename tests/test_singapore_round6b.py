import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import singapore_eval, singapore_prepare, singapore_report
from experiments.round6_report import RULES
from experiments.singapore_freeze import encode, sha

NAME = "data/2021.10.11.07.12.18_veh-50_00211_00304.db"


def database(location="sg-one-north", logfile=None, scenes=((b"s1", 100), (b"s2", 3))):
    """Minimal nuPlan-shaped database: one eligible 20 Hz scene and one too short."""
    db = sqlite3.connect(":memory:")
    db.executescript("""
        create table log(location text, logfile text);
        create table ego_pose(token blob, x real, y real, qw real, qx real, qy real, qz real);
        create table lidar_pc(token blob, scene_token blob, ego_pose_token blob, timestamp integer);
        create table category(token blob, name text);
        create table track(token blob, category_token blob);
        create table lidar_box(lidar_pc_token blob, track_token blob, x real, y real, yaw real,
                               length real, width real);
    """)
    db.execute("insert into log values(?,?)", (location, logfile or Path(NAME).stem))
    db.execute("insert into category values(?,?)", (b"c", "vehicle"))
    db.execute("insert into track values(?,?)", (b"car", b"c"))
    t0 = 0
    for scene, frames in scenes:
        for i in range(frames):
            token = scene + bytes([i])
            db.execute("insert into ego_pose values(?,?,?,?,?,?,?)", (token, i*.1, 0., 1., 0., 0., 0.))
            db.execute("insert into lidar_pc values(?,?,?,?)", (token, scene, token, t0 + i*100000))
            db.execute("insert into lidar_box values(?,?,?,?,?,?,?)", (token, b"car", 5., 0., 0., 4., 2.))
        t0 += 10**9
    return db


def empty():
    return dict(poses=[], times=[], T=[], S=[], parent=[], boxes=[], offsets=[0])


class ExtractionTests(unittest.TestCase):
    def test_eligible_scene_is_kept_and_short_scene_is_recorded(self):
        acc = empty()
        row = singapore_prepare.extract(database(), NAME, "sg-one-north", acc)
        self.assertEqual((row["scenes"], row["accepted"]), (2, 1))
        self.assertEqual(row["rejected"], {singapore_prepare.REASON: 1})
        self.assertEqual(row["parent"], "2021.10.11.07.12.18_veh-50")
        self.assertEqual(np.array(acc["poses"]).shape, (1, 65, 3))
        self.assertEqual(len(acc["offsets"]), 1 + 65)
        self.assertEqual(acc["times"][0][4], 0.)
        self.assertEqual(acc["S"], [b"s1".hex()])

    def test_location_and_log_name_must_match(self):
        with self.assertRaises(ValueError):
            singapore_prepare.extract(database(location="us-ma-boston"), NAME, "sg-one-north", empty())
        with self.assertRaises(ValueError):
            singapore_prepare.extract(database(logfile="other"), NAME, "sg-one-north", empty())


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.local = Path(self.tmp.name)
        self.patch = patch.object(singapore_prepare, "LOCAL", self.local)
        self.patch.start()
        record = json.loads(singapore_prepare.PUBLIC.read_text(encoding="utf-8"))
        self.good = sha(encode(record).encode())

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def write(self, freeze):
        chosen = [f"drive{i}" for i in range(50)]
        (self.local/"selection.json").write_text(encode(dict(chosen=chosen, reserve=[], inventory="x", freeze=freeze)))
        (self.local/"exclude.json").write_text(encode(dict(parent=[], S=[], T=[])))

    def test_missing_selection_is_refused(self):
        with self.assertRaises(ValueError):
            singapore_prepare.checked_selection()

    def test_selection_under_another_freeze_is_refused(self):
        self.write("another")
        with self.assertRaises(ValueError) as e:
            singapore_prepare.checked_selection()
        self.assertIn("another freeze", str(e.exception))

    def test_altered_exclusion_list_is_refused(self):
        self.write(self.good)
        with self.assertRaises(ValueError) as e:
            singapore_prepare.checked_selection()
        self.assertIn("Exclusion list changed", str(e.exception))


class LockTests(unittest.TestCase):
    def test_lock_check_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = {"texts": {"docs/singapore.md": "a"}, "files": {"x.pt": "1"}, "code": {"e.py": "c"}}
            with patch.object(singapore_eval, "LOCK", tmp/"lock.json"), \
                 patch.object(singapore_eval, "PUBLIC", tmp/"public.json"), \
                 patch.object(singapore_eval, "LOCAL", tmp), \
                 patch.object(singapore_eval, "manifest", lambda m: json.loads(json.dumps(state))), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    singapore_eval.check_lock("map")
                singapore_eval.lock("map")
                stamp = singapore_eval.check_lock("map")
                self.assertEqual(stamp, singapore_eval.check_lock())
                self.assertTrue(singapore_eval.status("map"))
                state["files"]["x.pt"] = "2"
                with self.assertRaises(SystemExit) as e:
                    singapore_eval.check_lock("map")
                self.assertIn("files:x.pt", str(e.exception))
                self.assertFalse(singapore_eval.status("map"))

    def test_outputs_without_lock_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"eval_student_17.npz").write_bytes(b"x")
            with patch.object(singapore_eval, "LOCK", tmp/"lock.json"), \
                 patch.object(singapore_eval, "PUBLIC", tmp/"public.json"), \
                 patch.object(singapore_eval, "LOCAL", tmp), \
                 patch.object(singapore_eval, "manifest", lambda m: {}):
                with self.assertRaises(SystemExit):
                    singapore_eval.lock("map")


class PolicyAndVerdictTests(unittest.TestCase):
    def test_first_plan_is_recorded_once(self):
        class Plans:
            calls = 0

            def plan(self, mode, pose, raw, actors):
                self.calls += 1
                return np.full((2, 6, 2), float(self.calls))
        p = singapore_eval.First(Plans())
        out = [p.plan("greedy", None, None, None) for _ in range(3)]
        self.assertEqual(out[-1][0, 0, 0], 3.)
        self.assertTrue((p.first == 1.).all())

    def test_amended_rules_and_verdicts(self):
        rules, minimum = singapore_report.amended_rules()
        self.assertEqual(rules, RULES)
        self.assertEqual(minimum, 2)
        ok = dict(P1=True, P2=True, G1=True, G2=True)
        enough = dict(rolling=5, hold=9)
        self.assertEqual(singapore_report.verdict(ok, enough, 2), "confirmed")
        self.assertEqual(singapore_report.verdict(dict(ok, P1=False), enough, 2), "not confirmed")
        self.assertEqual(singapore_report.verdict(dict(ok, G2=False), enough, 2), "rejected")
        self.assertEqual(singapore_report.verdict(dict(ok, P2=False), dict(rolling=1, hold=9), 2),
                         "inconclusive")

    def test_missing_primary_group_fails_its_criterion(self):
        rules, minimum = singapore_report.amended_rules()
        pairs = [["hold", "reaches_2m", "switch", "hard", 0., -.01, .01, 0, 3, 0, 0, 0],
                 ["all", "overlap", "switch", "hard", 0., 0., 0., 0, 3, 0, "", ""],
                 ["all", "off_map", "switch", "hard", 0., 0., 0., 0, 3, 0, "", ""]]
        rows, result, drives = singapore_report.decide(pairs, {"hold": (40, 3)}, rules, minimum)
        self.assertEqual(result, "inconclusive")
        self.assertFalse(rows[0][-1])
        self.assertEqual(drives, {"rolling": 0, "hold": 3})


if __name__ == "__main__":
    unittest.main()
