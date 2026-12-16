import unittest

import numpy as np

from experiments.v2_train import predict, train
from tests.test_v2_planner import synthetic

SMALL = dict(width=16, layers=1, heads=2, dropout=0., batch=16, lr=3e-3, weight_decay=0., epochs=4, patience=2, clip=1.)


class Training(unittest.TestCase):
    def test_runs_is_repeatable_and_keeps_the_best_epoch(self):
        training, table = synthetic(n=64, seed=1)
        validation, _ = synthetic(n=32, seed=2)
        runs = [train(training, validation, table, "route", 17, SMALL, log=lambda line: None) for _ in range(2)]
        (state, epoch, history), (state2, _, history2) = runs
        timeless = [[{k: v for k, v in h.items() if k != "seconds"} for h in run] for run in (history, history2)]
        self.assertEqual(*timeless)  # wall-clock seconds differ between runs
        self.assertEqual(epoch, int(np.argmin([h["val_ade"] for h in history])))
        for k in state:
            self.assertTrue((state[k] == state2[k]).all(), k)

    def test_resident_batches_train_alike(self):
        """The GPU path (every sample held as tensors, batches sliced there) on the CPU."""
        training, table = synthetic(n=64, seed=4)
        validation, _ = synthetic(n=32, seed=5)
        config = dict(SMALL, schedule="cosine")
        runs = [train(training, validation, table, "free", 37, config, log=lambda line: None, resident_batches=r)
                for r in (False, True)]
        (_, epoch, history), (_, epoch2, history2) = runs
        self.assertEqual(epoch, epoch2)
        for h, h2 in zip(history, history2):
            self.assertAlmostEqual(h["train_ade"], h2["train_ade"], places=3)
            self.assertAlmostEqual(h["val_ade"], h2["val_ade"], places=3)

    def test_predictions_keep_sample_order(self):
        from src.models.v2_planner import RegressionPlanner
        samples, table = synthetic(n=40, seed=3)
        model = RegressionPlanner(16, 1, 2, 0.)
        whole = predict(model, samples, table, True, size=7)
        one = predict(model, {k: v[5:6] for k, v in samples.items()}, table, True)
        np.testing.assert_allclose(whole[5:6], one, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
