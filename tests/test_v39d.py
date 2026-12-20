import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from v3 import train as baseline
from v39 import train
from v39.package import LOCK, ROOT, source


class TrainingTest(unittest.TestCase):
    def test_scope(self):
        record = source(LOCK)
        self.assertIn(b"samples_train0",record)
        self.assertIn(b"samples_pit3",record)
        for name in (b"samples_singapore",b"samples_boston",b"vegas",b"pilot.npz"):
            self.assertNotIn(name,record)

    def test_isolation(self):
        self.assertIs(train.fit.__globals__["factory"],train.factory)
        self.assertIs(baseline.fit.__globals__["factory"],baseline.factory)
        with self.assertRaises(ValueError):
            train.factory("attention")

    def test_missing(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                train.export(Path(tmp),"key")
            self.assertFalse((Path(tmp)/"v39d_results.zip").exists())

    def test_export_scope(self):
        with TemporaryDirectory() as tmp, patch.object(train,"complete",return_value=True):
            root = Path(tmp)
            for seed in train.SEEDS:
                folder = root/f"map_attention_{seed}"
                folder.mkdir()
                for file in ("model.pt","metrics.json","ignore.txt"):
                    (folder/file).write_text("test")
            train.export(root,"key")
            with ZipFile(root/"v39d_results.zip") as z:
                self.assertEqual(len(z.namelist()),6)
                self.assertFalse(any("ignore" in k for k in z.namelist()))
