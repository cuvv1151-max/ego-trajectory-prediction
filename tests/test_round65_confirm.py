import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import round65_confirm as rc

HEAD = ["seeds", "cohort", "metric", "clips", "drives", "switch", "other", "difference", "low", "high",
        "drives_lower", "drives_tied", "drives_higher"]


def table(path, primary, hold_high=.01, overlap=0., off_map=0.):
    rows = [["all_seeds", "all", "mean_error", 100, 10, 2, 1.9, primary, primary-.01, primary+.01, 0, 0, 0],
            ["all_seeds", "near_no_lead", "reaches_2m", 30, 8, .1, .2, -primary, -primary-.01, -primary+.01, 0, 0, 0],
            ["all_seeds", "hold", "reaches_2m", 50, 10, .02, .03, .005, 0., hold_high, 0, 0, 0],
            ["all_seeds", "all", "overlap", 100, 10, .05, .05, overlap, overlap-.01, overlap+.01, 0, 0, 0],
            ["all_seeds", "all", "off_map", 100, 10, .05, .05, off_map, off_map-.01, off_map+.01, 0, 0, 0],
            ["seed_17", "all", "mean_error", 100, 10, 2, 1, 9., 9., 9., 0, 0, 0]]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerows(rows)


class SelectionTests(unittest.TestCase):
    def run_select(self, tmp, **cue):
        for city in rc.CITIES:
            table(tmp/f"round65_calibration_{city}.csv", -.2)
            table(tmp/f"round65_cue_{city}.csv", -.1, **(cue if city == "singapore" else {}))
        with patch.object(rc, "RESULTS", tmp), patch.object(rc, "SELECTION", tmp/"sel.json"), patch("builtins.print"):
            rc.select()
        return json.loads((tmp/"sel.json").read_text())

    def test_variant_failing_a_guardrail_in_one_city_is_not_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self.run_select(Path(tmp), hold_high=.0159)
        self.assertEqual(record["variants"], ["calibrated"])
        self.assertFalse(record["checks"]["cue"]["singapore"]["G1"])
        self.assertTrue(record["checks"]["cue"]["boston"]["G1"])

    def test_both_selected_when_both_pass_and_record_is_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.assertEqual(self.run_select(tmp)["variants"], ["calibrated", "cue"])
            with self.assertRaises(SystemExit):
                self.run_select(tmp, off_map=.006)

    def test_only_fix_a_can_be_confirmed_here(self):
        with tempfile.TemporaryDirectory() as tmp:
            sel = Path(tmp)/"sel.json"
            with patch.object(rc, "SELECTION", sel):
                for variants, ok in (([], False), (["calibrated", "cue"], False), (["calibrated"], True)):
                    sel.write_text(json.dumps({"variants": variants}))
                    if ok:
                        self.assertEqual(rc.selected(), ("switch", "calibrated"))
                    else:
                        with self.assertRaises(SystemExit):
                            rc.selected()


class VerdictTests(unittest.TestCase):
    def rows(self, high=-.1, drives=50, hold=.01, overlap=0., off_map=0.):
        return {("all", "mean_error"): dict(drives=drives, difference=high-.05, high=high),
                ("hold", "reaches_2m"): dict(drives=50, difference=0., high=hold),
                ("all", "overlap"): dict(drives=50, difference=overlap, high=overlap),
                ("all", "off_map"): dict(drives=50, difference=off_map, high=off_map)}

    def test_verdicts(self):
        self.assertEqual(rc.verdict(self.rows(), "calibrated")[1], "confirmed")
        self.assertEqual(rc.verdict(self.rows(high=.01), "calibrated")[1], "not confirmed")
        self.assertEqual(rc.verdict(self.rows(off_map=.0051), "calibrated")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(high=.01, hold=.016), "calibrated")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(drives=1), "calibrated")[1], "inconclusive")
        results, _ = rc.verdict(self.rows(off_map=.005), "calibrated")
        self.assertEqual([r[0] for r in results], ["P1", "G1", "G2", "G3"])
        self.assertTrue(all(r[-1] for r in results))


class LockTests(unittest.TestCase):
    def test_lock_check_mismatch_and_late_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = {"texts": {"a": "1"}, "code": {"x": "1"}}
            with patch.object(rc, "manifest", lambda m: dict(state)), patch.object(rc, "LOCK", tmp/"local.json"), \
                 patch.object(rc, "PUBLIC", tmp/"public.json"), patch.object(rc, "folder", lambda part: tmp/part), \
                 patch("builtins.print"):
                with self.assertRaises(SystemExit):
                    rc.check_lock()
                rc.lock("map")
                stamp = rc.check_lock("map")
                self.assertEqual(stamp, rc.check_lock())
                state["code"] = {"x": "2"}
                with self.assertRaises(SystemExit):
                    rc.check_lock("map")
                with self.assertRaises(SystemExit):
                    rc.lock("map")
                (tmp/"local.json").unlink()
                (tmp/"holdout").mkdir()
                (tmp/"holdout"/"replay.npz").write_bytes(b"")
                with self.assertRaises(SystemExit):
                    rc.lock("map")


if __name__ == "__main__":
    unittest.main()
