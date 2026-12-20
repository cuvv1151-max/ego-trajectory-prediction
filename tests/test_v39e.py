import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import numpy as np
import torch

from v3_reports import v39e


def rows(overlap=0., off_map=0., hold_high=0., reference=1.6, candidate=1.5):
    return {("all", "overlap"): dict(difference=overlap),
            ("all", "off_map"): dict(difference=off_map),
            ("hold", "reaches_2m"): dict(high=hold_high),
            ("all", "mean_error"): dict(reference_value=reference, candidate_value=candidate)}


class Rule(unittest.TestCase):
    def test_adopted_only_within_margins_and_below_by_more_than_the_margin(self):
        out = v39e.decide(dict(boston=rows(candidate=1.592), singapore=rows(candidate=1.6)))
        # Two-city means 1.6 and 1.596: only 0.004 m lower.
        self.assertFalse(out["adopted"])
        self.assertEqual(out["decision"], "attention stays")
        out = v39e.decide(dict(boston=rows(candidate=1.578), singapore=rows(candidate=1.61)))
        self.assertTrue(out["adopted"])
        self.assertAlmostEqual(out["two_city_mean"]["candidate"], 1.594)
        self.assertEqual(out["decision"], "map_attention adopted as the V3 development encoder")
        out = v39e.decide(dict(boston=rows(candidate=1.4), singapore=rows(off_map=.0051, candidate=1.4)))
        self.assertFalse(out["adopted"])
        self.assertFalse(out["checks"]["singapore"]["off_map"])
        out = v39e.decide(dict(boston=rows(hold_high=.0151, candidate=1.4), singapore=rows(candidate=1.4)))
        self.assertFalse(out["within_margins"])
        out = v39e.decide(dict(boston=rows(overlap=.005, candidate=1.4), singapore=rows(candidate=1.4)))
        self.assertTrue(out["adopted"])


class Intervals(unittest.TestCase):
    def test_drive_bootstrap(self):
        diff = np.array([1., 1., 3., 3., 5.])
        parents = np.array(["a", "a", "b", "b", "c"])
        est, low, high = v39e.drive_interval(diff, parents, draws=2000)
        self.assertAlmostEqual(est, 2.6)
        self.assertTrue(1. <= low <= est <= high <= 5.)
        self.assertEqual(v39e.drive_interval(np.full(4, .5), np.array(list("abcd"))), (.5, .5, .5))


class Archive(unittest.TestCase):
    def test_finds_the_registered_results_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"artifacts/v3/v39d/results_x"
            folder.mkdir(parents=True)
            good, bad = folder/"v39d_results.zip", root/"artifacts/v3/v39d/v39d_results.zip"
            with ZipFile(good, "w") as z:
                for s in v39e.SEEDS:
                    for f in ("metrics.json", "model.pt"):
                        z.writestr(f"map_attention_{s}/{f}", "x")
            with ZipFile(bad, "w") as z:
                z.writestr("other", "x")
            digest = hashlib.sha256(good.read_bytes()).hexdigest()
            with mock.patch.object(v39e, "DIGEST", digest):
                self.assertEqual(v39e.archive(root), good)
            with mock.patch.object(v39e, "DIGEST", hashlib.sha256(bad.read_bytes()).hexdigest()):
                with self.assertRaises(ValueError):
                    v39e.archive(root)
            with mock.patch.object(v39e, "DIGEST", "0"*64), self.assertRaises(SystemExit):
                v39e.archive(root)


class Replay(unittest.TestCase):
    def test_map_attention_runs_through_the_v33_planner_and_resumes(self):
        from src.datasets.scene_context import MapIndex
        from src.models import mpc
        from tests.test_scene_context import LINES
        from tests.test_v2_dev_replay import SQUARE
        from tests.test_v2_policy import GROUPS
        from tests.test_v2_samples import logged
        from v39.attention import MapDiffusion

        class Waits:
            def plan(self, mode, pose, raw, actors):
                return np.zeros((len(pose), 6, 2))
        d, _ = logged(n=4, seed=9)
        d["poses"][:, :5, 0] = np.linspace(-4., 0., 5)*3  # 3 m/s: the diffusion model plans
        index = MapIndex.build(LINES, GROUPS)
        torch.manual_seed(0)
        model = MapDiffusion(16, 1, 2, 0., 1).eval()
        routes = [(10,), (), (30,), (10, -70)]
        with tempfile.TemporaryDirectory() as tmp:
            args = (d, index, [SQUARE], mpc.Drivable([SQUARE]), None, routes, model, Waits(), 17)
            first, _, planner = v39e.simulate(*args, cache=Path(tmp)/"steps", identity="key")
            self.assertGreater(planner.seconds_model, 0)
            cached = sorted(p.name for p in (Path(tmp)/"steps").iterdir())
            again, _, planner = v39e.simulate(*args, cache=Path(tmp)/"steps", identity="key")
            with self.assertRaises(ValueError):
                v39e.simulate(*args, cache=Path(tmp)/"steps", identity="other")
        self.assertTrue(any(n.startswith("draw") for n in cached))
        for k, v in first.items():
            self.assertEqual(v.shape, (4,), k)
            self.assertTrue(np.isfinite(v).all(), k)
            np.testing.assert_array_equal(v, again[k])


if __name__ == "__main__":
    unittest.main()
