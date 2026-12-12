import unittest
import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from experiments.train_bc import labels, histories, examples


class CloningTest(unittest.TestCase):
    def test_histories(self):
        grids = histories()
        self.assertEqual(len(grids), 7)
        self.assertEqual(grids[0], list(range(5)))
        self.assertEqual(grids[-1], [14, 19, 24, 29, 34])
        for i, ids in enumerate(grids):
            self.assertEqual(ids[-1], 4 + 5*i)
            self.assertEqual(sorted(set(ids)), ids)
            self.assertLessEqual(ids[-1] + 30, 64)

    def test_world_coordinates_and_candidate_order(self):
        t = np.arange(61)[None] * .1
        pose = np.array([[100., -12., np.pi / 2]])
        positions = np.stack([100 + 0*t, -12 + t], 2)
        pred = np.zeros((1, 4, 6, 2))
        pred[0, 1, :, 0] = .5 * np.arange(1, 7)
        self.assertEqual(labels(pred, pose, t, positions, 0).item(), 1)
        self.assertEqual(labels(pred[:, ::-1], pose, t, positions, 0).item(), 2)

    def test_future_changes_label_only(self):
        class Stub:
            def encode_candidates(self, pose, raw, actors):
                pred = torch.zeros(1, 4, 6, 2)
                pred[0, 1, :, 0] = .5 * torch.arange(1, 7)
                return pred, torch.zeros(1, 4), torch.from_numpy(raw)

        t = np.r_[[-2., -1.5, -1., -.5], np.arange(61)*.1][None]
        d = dict(poses=np.zeros((1, 65, 3)), times=t, boxes=np.zeros((0, 6)),
                 offsets=np.zeros(66, dtype=int))
        x, _, y = examples(Stub(), d)
        d["poses"][0, 35:, 0] = t[0, 35:] - 3.
        xx, _, yy = examples(Stub(), d)
        torch.testing.assert_close(x, xx)
        self.assertEqual(y[-1].item(), 0)
        self.assertEqual(yy[-1].item(), 1)
