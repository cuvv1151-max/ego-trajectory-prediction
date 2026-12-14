"""Regression checks for shared replay, start inputs and frozen model loading."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.datasets.replay import subset
from src.evaluation.replay import groups
from src.features.start import FEATURES, initial_features
from src.models.checkpoints import load_model
from src.models.start import Expert
from src.simulation.replay import run


class FrozenCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.pt"
        self.original = Expert()
        self.meta = dict(seed=17, split="dev-hash", mode="fusion")
        torch.save(dict(**self.meta, state=self.original.state_dict()), self.path)

    def test_legacy_quadratic_and_eval(self):
        net = load_model(Expert(), self.path, **self.meta, scale_kind="quadratic")
        self.assertFalse(net.training)
        for key, value in self.original.state_dict().items():
            self.assertTrue(torch.equal(net.state_dict()[key], value))

    def test_wrong_identity_rejected_before_loading(self):
        net = Expert()
        before = net.head.weight.detach().clone()
        for field, value in dict(seed=37, split="other", mode="lane", scale_kind="linear").items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                load_model(net, self.path, **{**self.meta, field: value})
            self.assertTrue(torch.equal(before, net.head.weight))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(poses=np.zeros((3, 65, 3)), boxes=np.zeros((195, 6)),
                      times=np.tile(np.r_[np.arange(-4, 0)*.5, np.arange(61)*.1], (3, 1)),
                      offsets=np.arange(196))
        self.d["boxes"][:, 1] = np.repeat([8, 12, 16], 65)

    def test_future_changes_label_only(self):
        x = initial_features(self.d)
        self.assertEqual(x.shape, (3, len(FEATURES)))
        self.assertTrue(groups(self.d)["hold"].all())
        self.d["poses"][:, 5:, 0] = 3
        self.d["boxes"].reshape(3, 65, 6)[:, 5:, 1] = 1
        self.assertTrue(groups(self.d)["start"].all())
        np.testing.assert_array_equal(initial_features(self.d), x)

    def test_noncontiguous_clips_preserve_leads(self):
        use = np.array([True, False, True])
        d = subset(self.d, use)
        self.assertEqual(d["offsets"][-1], len(d["boxes"]))
        np.testing.assert_array_equal(initial_features(d)[:, FEATURES.index("gap")], [8, 16])

    def test_replanning_schedule(self):
        frames = []

        class Stationary:
            def plan(self, mode, pose, raw, actors):
                return np.zeros((len(pose), 6, 2))

        d = self.d
        trace = run(Stationary(), "greedy", d["poses"][:, :5], d["times"][:, :5],
                    d["boxes"], d["offsets"], lambda *args: frames.append(args[-1][-1]))
        self.assertEqual(frames, list(range(4, 64, 5)))
        self.assertEqual(trace.shape, (3, 61, 6))
        np.testing.assert_array_equal(trace, 0)

