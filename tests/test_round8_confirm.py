import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import round8_confirm as rc
from experiments import round8_prepare


class VerdictTests(unittest.TestCase):
    def rows(self, high=-.01, hold=.01, off_map=0., mean_error=0., overlap=0., near=0., drives=70):
        return {("all", "overlap"): dict(drives=drives, difference=overlap, high=high),
                ("all", "mean_error"): dict(drives=drives, difference=mean_error, high=high),
                ("hold", "reaches_2m"): dict(drives=70, difference=0., high=hold),
                ("all", "off_map"): dict(drives=70, difference=off_map, high=off_map),
                ("near", "reaches_2m"): dict(drives=70, difference=near, high=near)}

    def test_c1_uses_overlap_and_four_guardrails(self):
        self.assertEqual(rc.verdict(self.rows(), "C1")[1], "confirmed")
        self.assertEqual(rc.verdict(self.rows(high=.001), "C1")[1], "not confirmed")
        self.assertEqual(rc.verdict(self.rows(near=-.021), "C1")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(mean_error=.051), "C1")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(hold=.016), "C1")[1], "rejected")
        self.assertEqual([r[0] for r in rc.verdict(self.rows(), "C1")[0]], ["P1", "G1", "G2", "G3", "G4"])

    def test_c3_uses_mean_error_and_two_guardrails(self):
        self.assertEqual(rc.verdict(self.rows(), "C3")[1], "confirmed")
        self.assertEqual(rc.verdict(self.rows(overlap=.0051), "C3")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(off_map=.0051), "C3")[1], "rejected")
        self.assertEqual(rc.verdict(self.rows(hold=.5, near=-.5), "C3")[1], "confirmed")
        self.assertEqual(rc.verdict(self.rows(drives=1), "C3")[1], "inconclusive")
        self.assertEqual(rc.PAIRS["C3"], ("S", "R0"))


class SealTests(unittest.TestCase):
    def test_lock_must_come_before_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"replay.npz").write_bytes(b"")
            with patch.object(rc, "manifest", lambda m: {"code": {}}), patch.object(rc, "LOCK", tmp/"local.json"), \
                 patch.object(rc, "PUBLIC", tmp/"public.json"), patch.object(rc, "FOLDER", tmp), patch("builtins.print"):
                with self.assertRaises(SystemExit):
                    rc.lock("map")

    def test_lock_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            state = {"code": {"a": "1"}}
            with patch.object(rc, "manifest", lambda m: dict(state)), patch.object(rc, "LOCK", tmp/"local.json"), \
                 patch.object(rc, "PUBLIC", tmp/"public.json"), patch.object(rc, "FOLDER", tmp), patch("builtins.print"):
                rc.lock("map")
                self.assertEqual(rc.check_lock("map"), rc.check_lock())
                state["code"] = {"a": "2"}
                with self.assertRaises(SystemExit):
                    rc.check_lock("map")

    def test_test_drives_are_sealed_without_the_public_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(round8_prepare, "LOCK", Path(tmp)/"missing.json"):
                with self.assertRaises(ValueError):
                    round8_prepare.drives()


if __name__ == "__main__":
    unittest.main()
