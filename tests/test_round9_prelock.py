import json
import unittest
from experiments.round9_prelock import ROOT, LOCK, verdict, sha, selection, SEL


class Round9Tests(unittest.TestCase):
    def test_gate(self):
        for value in (None, "rejected", "inconclusive", "not confirmed"):
            self.assertEqual(verdict("C2", -.2, [0]*4, 100, value), "descriptive")
        self.assertEqual(verdict("C3", -.2, [0]*4, 100), "descriptive")

    def test_boundaries(self):
        for label, limits in [("C1", [.015, .005, .05, -.02]), ("C2", [.005, .005, .015, .005])]:
            self.assertEqual(verdict(label, 0, limits, 2, "confirmed"), "not confirmed")
            self.assertEqual(verdict(label, -1e-9, limits, 2, "confirmed"), "confirmed")
            for i in range(4):
                values = limits.copy()
                values[i] += -1e-9 if values[i] < 0 else 1e-9
                self.assertEqual(verdict(label, -.1, values, 2, "confirmed"), "rejected")

    def test_insufficient(self):
        for n, guards in [(1, [0]*4), (3, [0]*3), (2, [0, 0, None, 0]), (4, [0, 0, float("nan"), 0])]:
            self.assertEqual(verdict("C1", -.1, guards, n), "inconclusive")

    def test_records(self):
        lock = json.loads((ROOT / LOCK).read_bytes())
        self.assertFalse(lock["test_access"])
        self.assertEqual(json.loads((ROOT / SEL).read_bytes()), selection())
        for path, digest in lock["texts"].items():
            self.assertEqual(sha(path), digest, path)
