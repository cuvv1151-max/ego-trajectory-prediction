from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from experiments import start_cli
from src.start_config import load_config


class StartConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "config.yaml"
        self.cfg = load_config("configs/start_expert.yaml", "train")

    def test_bundled_configs_can_run_in_sequence(self):
        replay = load_config("configs/boston.yaml", "evaluate")
        self.assertEqual(replay["run"], self.cfg["run"])
        self.assertLessEqual(set(replay["seeds"]), set(self.cfg["seeds"]))

    def test_overrides(self):
        cfg = load_config("configs/boston.yaml", "evaluate", "debug_1", 37)
        self.assertEqual(cfg["seeds"], [37])
        self.assertEqual(cfg["run"], "debug_1")

    def test_invalid_settings(self):
        for key, value in (("lr", float("nan")), ("threads", True), ("epochs", 0),
                           ("seeds", [17, 17]), ("seeds", [42]), ("batch_size", -1),
                           ("run", "../escape"), ("epoch", 40)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.path.write_text(yaml.safe_dump({**self.cfg, key: value}))
                load_config(self.path, "train")

    def test_invalid_modes(self):
        cfg = load_config("configs/boston.yaml", "evaluate")
        for modes in ([], ["base"], ["expert", "expert"]):
            self.path.write_text(yaml.safe_dump({**cfg, "variants": modes}))
            with self.assertRaises(ValueError):
                load_config(self.path, "evaluate")

    def test_wrong_stage_and_missing_seed(self):
        with self.assertRaises(ValueError):
            load_config("configs/boston.yaml", "train")
        self.path.write_text(yaml.safe_dump({**self.cfg, "seeds": [17]}))
        with self.assertRaises(ValueError):
            load_config(self.path, "train", seed=73)

    def test_map_required(self):
        with self.assertRaisesRegex(ValueError, "BOSTON_MAP"):
            start_cli.check_inputs(self.cfg, False, self.path.parent, None)

    def test_existing_run_is_protected(self):
        with patch.object(start_cli, "check_inputs"), patch.object(Path, "exists", return_value=True):
            with self.assertRaisesRegex(ValueError, "exists"):
                start_cli.execute(self.cfg, "train")

    def test_check_does_not_train_or_create_output(self):
        with patch.object(start_cli, "check_inputs"), patch.object(Path, "exists", return_value=False), \
                patch.object(Path, "mkdir") as mkdir, patch.object(start_cli.exp, "fit") as fit, \
                patch("builtins.print"):
            start_cli.execute(self.cfg, "train", check=True)
            mkdir.assert_not_called()
            fit.assert_not_called()

    def test_aggregate_separates_starts_and_holds(self):
        import csv
        folder = self.path.parent
        poses = np.zeros((2, 65, 3))
        poses[0, 5:, 0] = 3
        d = dict(poses=poses, times=np.tile(np.r_[np.arange(-4, 0)*.5, np.arange(61)*.1], (2, 1)),
                 T=np.arange(2))
        metrics = {key: np.zeros(2) for key in start_cli.exp.METRICS}
        metrics["reaches_2m"] = np.array([1, 0])
        np.savez(folder / "h57_weighted_17.npz", T=d["T"], first=np.zeros((2, 6, 2)), **metrics)
        with patch.object(start_cli.exp, "load", return_value=d):
            start_cli.summarize(folder, dict(seeds=[17], variants=["weighted"]))
        with (folder / "metrics.csv").open() as f:
            row = next(csv.DictReader(f))
        self.assertEqual(float(row["start_rate"]), 1)
        self.assertEqual(float(row["false_departure_rate"]), 0)
        self.assertAlmostEqual(float(row["ade_3s"]), 1.5)

