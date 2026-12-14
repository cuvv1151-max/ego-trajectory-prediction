import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import round7_confirm as rc
from experiments import round7_prepare

HEAD = ["seeds", "cohort", "metric", "clips", "drives", "executor", "ppo", "difference", "low", "high",
        "drives_lower", "drives_tied", "drives_higher"]


def ppo_table(path, mean_error=-.01, hold_high=.01, off_map=0., overlap=0., near=0.):
    rows = [["all_seeds", "all", "mean_error", 10, 5, 2, 2, mean_error, 0, 0, 0, 0, 0],
            ["all_seeds", "hold", "reaches_2m", 10, 5, 0, 0, 0, 0, hold_high, 0, 0, 0],
            ["all_seeds", "all", "off_map", 10, 5, 0, 0, off_map, 0, 0, 0, 0, 0],
            ["all_seeds", "all", "overlap", 10, 5, 0, 0, overlap, 0, 0, 0, 0, 0],
            ["all_seeds", "near", "reaches_2m", 10, 5, 0, 0, near, 0, 0, 0, 0, 0]]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerows(rows)


class SelectTests(unittest.TestCase):
    def run_select(self, chosen=None, verdict="continue", singapore=None):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"exec.json").write_text(json.dumps({"chosen": chosen, "executor": "mpc" if chosen else "pursuit"}))
            (tmp/"stop.json").write_text(json.dumps({"verdict": verdict}))
            ppo_table(tmp/"round7_ppo_boston.csv")
            ppo_table(tmp/"round7_ppo_singapore.csv", **(singapore or {}))
            with patch.object(rc, "CHOICE", tmp/"exec.json"), patch.object(rc, "STOP", tmp/"stop.json"), \
                 patch.object(rc, "RESULTS", tmp), patch.object(rc, "SELECTION", tmp/"sel.json"), patch("builtins.print"):
                rc.select()
                return json.loads((tmp/"sel.json").read_text())

    def test_ppo_alone_goes_forward_against_the_pursuit_tracker(self):
        record = self.run_select()
        self.assertEqual(record["comparisons"], ["C2"])
        self.assertEqual(record["c2_baseline"], "R0")
        self.assertEqual(record["systems"], ["R0", "R2", "S"])

    def test_guardrail_failure_or_stop_rule_drops_ppo(self):
        self.assertEqual(self.run_select(singapore=dict(hold_high=.0151))["comparisons"], [])
        self.assertEqual(self.run_select(singapore=dict(mean_error=.001))["comparisons"], [])
        self.assertEqual(self.run_select(verdict="stop")["comparisons"], [])

    def test_chosen_mpc_adds_c1_and_becomes_the_ppo_baseline(self):
        record = self.run_select(chosen="mpc3")
        self.assertEqual(record["comparisons"], ["C1", "C2"])
        self.assertEqual((record["c2_baseline"], record["systems"]), ("R1", ["R0", "R1", "R2", "S"]))


class VerdictTests(unittest.TestCase):
    def rows(self, primary_high=-.01, hold=.01, off_map=0., other=0., near=0., drives=70):
        return {("all", "mean_error"): dict(drives=drives, difference=other, high=primary_high),
                ("all", "overlap"): dict(drives=drives, difference=other, high=primary_high),
                ("hold", "reaches_2m"): dict(drives=70, difference=0., high=hold),
                ("all", "off_map"): dict(drives=70, difference=off_map, high=off_map),
                ("near", "reaches_2m"): dict(drives=70, difference=near, high=near)}

    def test_verdicts_for_both_comparisons(self):
        for comparison in ("C1", "C2"):
            self.assertEqual(rc.verdict(self.rows(), comparison)[1], "confirmed")
            self.assertEqual(rc.verdict(self.rows(primary_high=.001), comparison)[1], "not confirmed")
            self.assertEqual(rc.verdict(self.rows(hold=.016), comparison)[1], "rejected")
            self.assertEqual(rc.verdict(self.rows(near=-.021), comparison)[1], "rejected")
            self.assertEqual(rc.verdict(self.rows(drives=1), comparison)[1], "inconclusive")
        self.assertEqual(rc.verdict(self.rows(other=.051), "C1")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(other=.006), "C2")[1], "rejected")


class ContactSideTests(unittest.TestCase):
    def test_first_contact_is_classified_by_the_touched_vehicle_position(self):
        n = 3
        times = np.tile(np.r_[np.arange(-4, 1)*.5, np.arange(1, 61)*.1], (n, 1))
        boxes, offsets = [], [0]
        for i in range(n):
            for f in range(65):
                if f == 14 and i == 0:
                    boxes.append([1, 4.5, 0., 0., 4.5, 1.9])      # ahead of the ego centre
                if f == 20 and i == 1:
                    boxes.append([2, -1.5, 0., 0., 4.5, 1.9])     # behind the ego centre
                offsets.append(len(boxes))
        trace = np.zeros((n, 61, 6))
        d = dict(times=times, boxes=np.array(boxes, float), offsets=np.array(offsets))
        np.testing.assert_array_equal(rc.contact_side(trace, d), [1, 2, 0])


class SealTests(unittest.TestCase):
    def test_lock_must_come_before_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"replay.npz").write_bytes(b"")
            with patch.object(rc, "manifest", lambda m: {"code": {}}), patch.object(rc, "LOCK", tmp/"local.json"), \
                 patch.object(rc, "PUBLIC", tmp/"public.json"), patch.object(rc, "FOLDER", tmp), patch("builtins.print"):
                with self.assertRaises(SystemExit):
                    rc.lock("map")

    def test_test_drives_are_sealed_without_the_public_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(round7_prepare, "LOCK", Path(tmp)/"missing.json"):
                with self.assertRaises(ValueError):
                    round7_prepare.drives()


if __name__ == "__main__":
    unittest.main()
