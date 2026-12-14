import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import round65_calibrate as rc
from experiments.history55 import METRICS, SEEDS

DIGEST = "test-split"
from src.models import calibration


def clips(n, rng, speed=None):
    v = rng.uniform(0, 12, n) if speed is None else np.full(n, speed)
    prior = np.zeros((n, 6, 2))
    prior[:, :, 0] = v[:, None]*.5*np.arange(1, 7)
    return v, prior


class CalibrationTests(unittest.TestCase):
    def test_fit_recovers_scale_and_lateral_drift(self):
        rng = np.random.default_rng(0)
        v, prior = clips(4000, rng)
        truth = prior + rng.normal(0, .05, prior.shape)
        truth[:, :, 1] += np.outer(v, np.linspace(.001, .02, 6))
        pred = truth.copy()
        pred[:, :, 0] /= np.linspace(1.01, 1.03, 6)
        pred[:, :, 1] -= np.outer(v, np.linspace(.001, .02, 6))
        a, c, n = calibration.fit(pred, truth, prior)
        np.testing.assert_allclose(a, np.linspace(1.01, 1.03, 6), atol=2e-3)
        np.testing.assert_allclose(c, np.linspace(.001, .02, 6), atol=2e-3)
        self.assertEqual(n, int((v >= .5).sum()))

    def test_stationary_plans_are_unchanged_and_dtype_kept(self):
        rng = np.random.default_rng(1)
        _, prior = clips(5, rng, speed=0.)
        pred = rng.normal(0, .1, (5, 6, 2)).astype(np.float32)
        out = calibration.apply(pred, prior, np.full(6, 1.1), np.full(6, .5))
        np.testing.assert_allclose(out[:, :, 1], pred[:, :, 1])
        np.testing.assert_allclose(out[:, :, 0], pred[:, :, 0]*1.1, rtol=1e-6)
        self.assertEqual(out.dtype, np.float32)

    def test_too_few_moving_clips_is_refused(self):
        rng = np.random.default_rng(2)
        _, prior = clips(50, rng, speed=5.)
        with self.assertRaises(ValueError):
            calibration.fit(prior, prior, prior)

    def test_wrapper_calibrates_only_the_trajectory(self):
        class Net:
            def __call__(self, seq, prior, ctx):
                return torch.ones(2, 6, 2), "extra"
        prior = torch.zeros(2, 6, 2)
        prior[:, 0, 0] = 1.
        out = rc.Calibrated(Net(), np.full(6, 2.), np.full(6, .1))(None, prior, None)
        self.assertEqual(out[1], "extra")
        np.testing.assert_allclose(out[0][:, :, 0].numpy(), 2.)
        np.testing.assert_allclose(out[0][:, :, 1].numpy(), 1.2, rtol=1e-6)

    def test_calibration_must_match_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(rc, "path", lambda s: Path(tmp)/f"c{s}.npz"), patch.object(rc, "digest", lambda: DIGEST):
                np.savez(rc.path(17), seed=17, split="other", parts=np.array(rc.TRAIN), a=np.ones(6), c=np.zeros(6))
                with self.assertRaises(ValueError):
                    rc.read(17)
                np.savez(rc.path(17), seed=17, split=DIGEST, parts=np.array(rc.TRAIN), a=np.ones(6), c=np.zeros(6))
                a, c = rc.read(17)
                np.testing.assert_array_equal(a, np.ones(6))


class ReportTests(unittest.TestCase):
    def test_report_pairs_variants_by_drive(self):
        rng = np.random.default_rng(3)
        n = 40
        poses = np.zeros((n, 17, 3))
        poses[:, 4:, 0] = np.where(np.arange(n) % 2, 1., 0.)[:, None]*np.arange(13)
        poses[:20, 3, 0] = -1.
        times = np.tile(np.arange(-4, 13)*.5, (n, 1))
        d = dict(T=np.arange(n), parent=np.repeat(np.array(list("abcdefgh")), 5), poses=poses, times=times)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for s in SEEDS:
                base = {k: rng.uniform(0, 1, n) for k in METRICS}
                for v, shift in zip(rc.VARIANTS, (0., -.1)):
                    vals = {k: base[k] + (shift if k == "mean_error" else 0.) for k in METRICS}
                    np.savez(tmp/f"{v}_{s}.npz", seed=s, variant=v, split=DIGEST, T=d["T"], **vals)
            with patch.object(rc, "load", lambda part: d), patch.object(rc, "digest", lambda: DIGEST), patch.object(rc, "output", lambda v, s, c: tmp/f"{v}_{s}.npz"), \
                 patch.object(rc, "DIR", tmp), patch.object(rc, "RESULTS", tmp), patch("builtins.print"):
                rc.report()
            with (tmp/"round65_calibration_boston.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        first = rows[0]
        self.assertEqual((first["seeds"], first["cohort"], first["metric"]), ("all_seeds", "all", "mean_error"))
        self.assertAlmostEqual(float(first["difference"]), -.1, places=6)
        self.assertEqual(int(first["drives_lower"]), 8)
        # The synthetic data has no rolling starts, so that row is skipped for every seed group.
        self.assertEqual(len(rows), 5*(len(rc.ROWS)-1))
        self.assertNotIn("rolling", {r["cohort"] for r in rows})


if __name__ == "__main__":
    unittest.main()
