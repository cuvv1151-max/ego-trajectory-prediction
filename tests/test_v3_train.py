import json
from pathlib import Path
import tempfile
import unittest

from v3 import prepare, train


class TrainingTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(set(train.JOBS), {(mode, seed) for mode in ("flat", "mean", "attention")
                                          for seed in (17,37,73)})
        self.assertEqual(len(train.JOBS), 9)
        self.assertEqual(sum(train.p2.parts("A3"), ()), prepare.PARTS)

    def test_excluded_inputs(self):
        self.assertEqual(len(prepare.DATA), 10)
        for name in prepare.DATA:
            self.assertNotIn("vegas", name)
            self.assertNotIn("singapore", name)
            self.assertNotIn("samples_boston", name)
        self.assertNotIn("v3/audit.py", prepare.CODE)

    def test_overlap(self):
        seen = set()
        prepare.check_disjoint(seen, ["a", "a"], "train0")
        with self.assertRaises(ValueError):
            prepare.check_disjoint(seen, ["a","b"], "train3")

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"flat_17"
            self.assertFalse(train.complete(folder,"flat",17,"data"))
            folder.mkdir()
            weight = folder/"model.pt"
            weight.write_bytes(b"demo")
            record = dict(mode="flat", seed=17, inputs="data", weights=prepare.digest(weight))
            (folder/"metrics.json").write_text(json.dumps(record), encoding="utf8")
            self.assertTrue(train.complete(folder,"flat",17,"data"))
            with self.assertRaises(ValueError):
                train.complete(folder,"mean",17,"data")
            with self.assertRaises(ValueError):
                train.complete(folder,"flat",17,"other")
            weight.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                train.complete(folder,"flat",17,"data")
