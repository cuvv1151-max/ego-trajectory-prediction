import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from experiments import v2_p2_train, v2_p4
from src.datasets.scene_context import MapIndex
from tests.test_scene_context import LINES
from tests.test_v2_p2 import SMALL
from tests.test_v2_planner import synthetic
from tests.test_v2_policy import GROUPS
from tests.test_v2_samples import logged


def patched(folder):
    """v2_p4 writing and reading in folder, with stand-in G models there."""
    return [mock.patch.object(v2_p4, k, v) for k, v in dict(
        FOLDER=folder, REPLAYS=folder/"replays", RESULTS=folder, HARD=folder/"hard.json",
        SELECTION=folder/"selection.json",
        model_path=lambda name, seed: folder/(f"g_{seed}.pt" if name == v2_p4.G else f"p4_{name}_{seed}.pt")).items()]


def mined(folder, part, seed, error, overlap, hold, moved):
    n = len(error)
    np.savez(folder/"replays"/f"p4_mine_{part}_{seed}.npz", T=np.array([f"{part}-{i}" for i in range(n)]),
             model_sha256=v2_p4.hashlib.sha256((folder/f"g_{seed}.pt").read_bytes()).hexdigest(),
             mean_error=np.float32(error), overlap=np.float32(overlap), hold=np.array(hold, bool),
             reaches_2m=np.float32(moved))


class HardClips(unittest.TestCase):
    def test_kinds_threshold_and_sample_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"replays").mkdir()
            patches = patched(folder)
            for p in patches:
                p.start()
            try:
                for seed in v2_p4.SEEDS:
                    (folder/f"g_{seed}.pt").write_bytes(f"model {seed}".encode())
                    for j, part in enumerate(v2_p4.PARTS):
                        # Ten clips per part: errors 0..9 plus the part's number, one contact, one hold
                        # that departs and one that stays.
                        error = np.arange(10.) + j
                        overlap = np.eye(10)[2]
                        hold, moved = np.eye(10)[[4, 5]].sum(0), np.eye(10)[4]
                        mined(folder, part, seed, error, overlap, hold, moved)
                v2_p4.hard()
                summary = json.loads((folder/"hard.json").read_text())
                with np.load(folder/"p4_hard_17.npz") as z:
                    record = {k: z[k] for k in z}
                # Samples: every clip at two ticks, written for the parts in their own order.
                for part in v2_p4.PARTS:
                    np.savez(folder/f"samples_{part}.npz", T=np.array([f"{part}-{i}" for i in range(10)]),
                             clip=np.repeat(np.arange(10), 2))
                mask = v2_p4.hard_rows(17, v2_p4.PARTS, folder)
                np.savez(folder/"samples_pit0.npz", T=np.array([f"other-{i}" for i in range(10)]),
                         clip=np.repeat(np.arange(10), 2))
                with self.assertRaises(SystemExit):
                    v2_p4.hard_rows(17, v2_p4.PARTS, folder)
            finally:
                for p in patches:
                    p.stop()
        errors = np.concatenate([np.arange(10.) + j for j in range(6)])
        threshold = np.quantile(errors, .9)
        self.assertAlmostEqual(float(record["threshold"]), threshold)
        large = errors >= threshold
        self.assertEqual(int(record["large"].sum()), int(large.sum()))
        self.assertEqual((int(record["contact"].sum()), int(record["departure"].sum())), (6, 6))
        hard = large.reshape(6, 10) | np.eye(10)[[2, 4]].sum(0).astype(bool)
        self.assertEqual(len(record["clip"]), int(hard.sum()))
        self.assertEqual(summary["seeds"]["37"]["hard"], int(hard.sum()))
        self.assertEqual(summary["seeds"]["17"]["parts"]["pit2"]["large"], int(large.reshape(6, 10)[5].sum()))
        np.testing.assert_array_equal(mask, np.repeat(hard.ravel(), 2))

    def test_reweighting_appends_copies(self):
        samples = dict(a=np.arange(5), b=np.arange(10).reshape(5, 2))
        out = v2_p4.reweighted(samples, np.array([0, 1, 0, 0, 1], bool), 3)
        np.testing.assert_array_equal(out["a"], [0, 1, 2, 3, 4, 1, 1, 4, 4])
        np.testing.assert_array_equal(out["b"][5:], [[2, 3], [2, 3], [8, 9], [8, 9]])
        same = v2_p4.reweighted(samples, np.zeros(5, bool), 4)
        np.testing.assert_array_equal(same["a"], samples["a"])


class Training(unittest.TestCase):
    def test_train_draws_hard_samples_k_times_and_saves(self):
        training, table = synthetic(n=40, seed=1)
        validation, _ = synthetic(n=16, seed=2)
        table.sha256 = dict(boston="b", pittsburgh="p")
        mask = np.zeros(40, bool)
        mask[:6] = True
        seen = {}
        fit = v2_p2_train.fit

        def spy(train_rows, *args, **kwargs):
            seen["rows"] = len(train_rows["target"])
            return fit(train_rows, *args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"p4_hard_37.npz").write_bytes(b"hard")
            patches = patched(folder) + [
                mock.patch.object(v2_p2_train, "DIFFUSION", SMALL),
                mock.patch.object(v2_p2_train, "recipe_for", lambda name: "A3"),
                mock.patch.object(v2_p2_train, "load_pool", lambda recipe: (training, validation, table)),
                mock.patch.object(v2_p2_train, "fit", spy),
                mock.patch.object(v2_p4, "hard_rows", lambda seed, parts: mask),
                mock.patch.object(v2_p4, "hard_path", lambda seed: folder/f"p4_hard_{seed}.npz")]
            for p in patches:
                p.start()
            try:
                v2_p4.train("W4", "37")
                saved = torch.load(folder/"p4_W4_37.pt", weights_only=False)
                record = json.loads((folder/"v2_p4_train_W4_37.json").read_text())
                with self.assertRaises(SystemExit):
                    v2_p4.train("W4", "37")
                with self.assertRaises(SystemExit):
                    v2_p4.train("W3", "37")
            finally:
                for p in patches:
                    p.stop()
        self.assertEqual(seen["rows"], 40 + 3*6)
        self.assertEqual((saved["head"], saved["variant"], saved["seed"], saved["hard"]["k"]), ("diffusion", "route", 37, 4))
        self.assertEqual(record["samples"], dict(train=40, hard=6, rows=58, validation=16))


class Replays(unittest.TestCase):
    def test_mining_and_development_replays_are_saved(self):
        import experiments.round65_calibrate as calibrate
        import experiments.v2_dev_replay as p1
        from experiments.round7_mpc import METRICS
        from src.models.v2_diffusion import DiffusionPlanner
        from tests.test_v2_dev_replay import SQUARE
        d, _ = logged(n=4, seed=9)
        d.update(T=np.array([f"{i:02x}" for i in range(4)]), parent=np.array(["a", "a", "b", "b"]))

        class Waits:
            """A stand-in for R0's planner, through V1Policy: always plans to stay."""
            def plan(self, mode, pose, raw, actors):
                return np.zeros((len(pose), 6, 2))
        checked = []
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"replays").mkdir()
            np.savez(folder/"signals.npz", T=d["T"], episode=np.zeros(0, int), frame=np.zeros(0, int),
                     connector=np.zeros(0, int), status=np.zeros(0, str))
            torch.manual_seed(0)
            torch.save(dict(state=DiffusionPlanner(16, 1, 2, 0., 1).state_dict(), head="diffusion", variant="route",
                            seed=73, config=SMALL), folder/"g_73.pt")
            torch.save(dict(state=DiffusionPlanner(16, 1, 2, 0., 1).state_dict(), head="diffusion", variant="route",
                            seed=73, config=SMALL), folder/"p4_W2_73.pt")
            patches = patched(folder) + [mock.patch.object(v2_p4, k, v) for k, v in dict(
                load=lambda name: d, signals=lambda name: folder/"signals.npz",
                read_routes=lambda name, d: [(10,), (), (30,), (10, -70)],
                r0_planner=lambda seed, path, d: checked.append(seed) or Waits()).items()]
            patches += [mock.patch.object(p1, "index_for", lambda path, name: (
                (LINES, {1: SQUARE}, [], {}), MapIndex.build(LINES, GROUPS))),
                mock.patch.object(calibrate, "policy", lambda seed, path, variant: Waits())]
            for p in patches:
                p.start()
            try:
                v2_p4.replay(Path("map.gpkg"), "train0", [(folder/"g_73.pt", 73, v2_p4.mine_output("train0", 73))],
                             check=False)
                v2_p4.replay(Path("map.gpkg"), "boston", [(folder/"p4_W2_73.pt", 73, v2_p4.output("boston", "W2", 73))])
                saved = {k: dict(np.load(path)) for k, path in (("mine", v2_p4.mine_output("train0", 73)),
                                                                ("dev", v2_p4.output("boston", "W2", 73)))}
            finally:
                for p in patches:
                    p.stop()
        self.assertEqual(checked, [73])  # only the development replay checks R0's gate drives
        for values in saved.values():
            self.assertEqual(values["hold"].shape, (4,))
            for metric in METRICS:
                self.assertEqual(values[metric].shape, (4,), metric)
                self.assertTrue(np.isfinite(values[metric]).all(), metric)
        self.assertEqual(str(saved["dev"]["model"]), "p4_W2_73.pt")
        self.assertEqual(v2_p4.output("singapore", "W4", 17).name, "p4_W4_17_HL_H2_singapore.npz")
        self.assertEqual(v2_p4.mine_output("pit2", 37).name, "p4_mine_pit2_37.npz")


class Rule(unittest.TestCase):
    def choose(self, cities):
        """cities: {name: {candidate: (overlap, off_map, hold_high, error)}}; G's error is 1.6 in both."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            patches = patched(folder)
            for p in patches:
                p.start()
            try:
                for name, table in cities.items():
                    with v2_p4.report_path(name).open("w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "difference", "low", "high",
                                    "reference_value", "candidate_value"])
                        for c, (overlap, off_map, hold_high, error) in table.items():
                            for reference, ref_error in (("R1", 1.7), ("G", 1.6)):
                                w.writerow([reference, c, "all_seeds", "all", "overlap", overlap, 0, 0, 0, 0])
                                w.writerow([reference, c, "all_seeds", "all", "off_map", off_map, 0, 0, 0, 0])
                                w.writerow([reference, c, "all_seeds", "hold", "reaches_2m", 0, 0, hold_high, 0, 0])
                                w.writerow([reference, c, "all_seeds", "all", "mean_error", error - ref_error, -1, 1,
                                            ref_error, error])
                                w.writerow([reference, c, "seed_17", "all", "mean_error", 9, 9, 9, 9, 9])
                v2_p4.choose()
                return json.loads((folder/"selection.json").read_text())
            finally:
                for p in patches:
                    p.stop()

    def test_a_qualifying_candidate_must_beat_g_by_the_margin(self):
        record = self.choose(dict(boston=dict(W2=(.0, .0, .0, 1.58), W4=(.0, .0, .0, 1.50)),
                                  singapore=dict(W2=(.0, .0, .0, 1.60), W4=(.006, .0, .0, 1.50))))
        # W4 fails Singapore overlap; W2's two-city mean is 1.59, more than 0.005 m below G's 1.6.
        self.assertEqual((record["qualifying"], record["best"], record["chosen"]), (["W2"], "W2", "W2"))
        self.assertEqual(record["decision"], "W2 replaces G")
        self.assertAlmostEqual(record["G"]["two_city_mean"], 1.6)
        record = self.choose(dict(boston=dict(W2=(.0, .0, .0, 1.592), W4=(.0, .0, .016, 1.4)),
                                  singapore=dict(W2=(.0, .0, .0, 1.6), W4=(.0, .0, .0, 1.4))))
        # W4 fails Boston holds; W2 is only 0.004 m below G.
        self.assertEqual((record["best"], record["chosen"], record["decision"]), ("W2", "G", "G stays"))
        record = self.choose(dict(boston=dict(W2=(.0, .0051, .0, 1.0), W4=(.0, .0, .0, 1.0)),
                                  singapore=dict(W2=(.0, .0, .0, 1.0), W4=(.0, .0, .0151, 1.0))))
        self.assertEqual((record["qualifying"], record["chosen"]), ([], "G"))


if __name__ == "__main__":
    unittest.main()
