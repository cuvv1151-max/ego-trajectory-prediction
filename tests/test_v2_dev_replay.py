import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import experiments.v2_dev_replay as dev
from src.datasets.scene_context import MapIndex
from src.models.v2_planner import RegressionPlanner
from tests.test_scene_context import LINES
from tests.test_v2_samples import logged

GROUPS = {1: 10, 2: 10, 3: 30, -7: -70}
SQUARE = np.array([[-300., -300.], [300., -300.], [300., 300.], [-300., 300.]])


class Replay(unittest.TestCase):
    """One set's replays with the data loaders replaced by a synthetic set."""

    def test_replays_are_saved_with_metrics(self):
        d, _ = logged(n=4, seed=9)
        d.update(T=np.array([f"{i:02x}" for i in range(4)]), parent=np.array(["a", "a", "b", "b"]))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.savez(folder/"signals.npz", T=d["T"], episode=np.zeros(0, int), frame=np.zeros(0, int),
                     connector=np.zeros(0, int), status=np.zeros(0, str))
            torch.manual_seed(0)
            for variant in ("route", "free"):
                torch.save(dict(state=RegressionPlanner(16, 1, 2, 0.).state_dict(), variant=variant, seed=17,
                                config=dict(width=16, layers=1, heads=2, dropout=0.)), folder/f"p1_{variant}_17.pt")
            replaced = dict(load=lambda name: d, signals=lambda name: folder/"signals.npz",
                            read_routes=lambda name, d: [(10,), (), (30,), (10, -70)],
                            index_for=lambda path, name: ((LINES, {1: SQUARE}, [], {}), MapIndex.build(LINES, GROUPS)),
                            FOLDER=folder, REPLAYS=folder/"replays")
            original = {k: getattr(dev, k) for k in replaced}
            try:
                for k, v in replaced.items():
                    setattr(dev, k, v)
                (folder/"replays").mkdir()
                dev.replay(Path("map.gpkg"), "boston", [("route", 17, "pursuit"), ("free", 17, "H2")])
                saved = {}
                for variant, executor in (("route", "pursuit"), ("free", "H2")):
                    with np.load(dev.output("boston", variant, 17, executor)) as z:
                        saved[variant] = {k: z[k] for k in z}
            finally:
                for k, v in original.items():
                    setattr(dev, k, v)
        for values in saved.values():
            for metric in dev.METRICS:
                self.assertEqual(values[metric].shape, (4,), metric)
                self.assertTrue(np.isfinite(values[metric]).all(), metric)
        self.assertEqual(str(saved["free"]["executor"]), "H2")


if __name__ == "__main__":
    unittest.main()
