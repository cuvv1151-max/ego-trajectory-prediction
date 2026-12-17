import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from experiments import v2_p2_dev, v2_p2_train
from src.datasets.scene_context import MapIndex
from src.datasets.v2_samples import build
from src.models.v2_planner import batch, merge_tables, mirror
from tests.test_scene_context import LINES
from tests.test_v2_planner import synthetic
from tests.test_v2_policy import GROUPS
from tests.test_v2_samples import logged

SMALL = dict(width=16, layers=1, heads=2, dropout=0., denoiser_layers=1, batch=16, lr=3e-3, weight_decay=0.,
             epochs=3, patience=2, clip=1., schedule="cosine")


def reflect(d):
    """The same drives in a world reflected across its x axis."""
    out = dict(d)
    out["poses"] = d["poses"]*np.array([1, -1, -1])
    out["boxes"] = d["boxes"]*np.array([1, 1, -1, -1, 1, 1])
    return out


class Mirror(unittest.TestCase):
    def test_mirror_equals_tokens_of_the_reflected_world(self):
        """Mirroring a batch gives exactly the tokens built from a reflected world, so a mirrored
        right-hand traffic scene is a real left-hand one."""
        d, _ = logged(n=6, seed=11)
        index = MapIndex.build(LINES, GROUPS)
        flipped = MapIndex.build({k: v*np.array([1, -1]) for k, v in LINES.items()}, GROUPS)
        routes = [(10,), (), (30, -70), (10, 30), (-70,), (10,)]
        for tick in (0, 15):
            plain = build(d, index, routes=routes, ticks=(tick,))
            other = build(reflect(d), flipped, routes=routes, ticks=(tick,))
            rows = np.arange(6)
            a, b = batch(plain, rows, index, trim=False), batch(other, rows, flipped, trim=False)
            mirrored, target = mirror(a, torch.from_numpy(plain["target"]), torch.ones(6, dtype=torch.bool))
            for key in b:
                torch.testing.assert_close(mirrored[key], b[key], atol=1e-4, rtol=0, msg=key)
            torch.testing.assert_close(target, torch.from_numpy(other["target"]), atol=1e-4, rtol=0)

    def test_only_flipped_rows_change_and_twice_is_identity(self):
        samples, table = synthetic(n=8, seed=2)
        b, target = batch(samples, np.arange(8), table), torch.from_numpy(samples["target"])
        flip = torch.tensor([True, False]*4)
        once, t1 = mirror(b, target, flip)
        twice, t2 = mirror(once, t1, flip)
        for key in b:
            self.assertTrue(torch.equal(twice[key], b[key]), key)
            self.assertTrue(torch.equal(once[key][~flip], b[key][~flip]), key)
        self.assertTrue(torch.equal(t2, target))
        torch.testing.assert_close(once["lanes"][flip][..., [0, 2]], b["lanes"][flip][..., [0, 2]])
        torch.testing.assert_close(once["lanes"][flip][..., [1, 3]], -b["lanes"][flip][..., [1, 3]])
        torch.testing.assert_close(once["agents"][flip][..., 4:], b["agents"][flip][..., 4:])


class Pool(unittest.TestCase):
    def test_merged_table_reads_each_citys_own_lanes(self):
        boston, table_b = synthetic(n=5, segments=30, seed=1)
        pitt, table_p = synthetic(n=4, segments=20, seed=2)
        table_b.sha256, table_p.sha256 = "b", "p"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for c, t in (("boston", table_b), ("pittsburgh", table_p)):
                np.savez(folder/f"segments_{c}.npz", points=t.points, heading=t.heading, sha256=t.sha256)
            for name in ("train0", "train1", "train2", "train3"):
                np.savez(folder/f"samples_{name}.npz", segments_sha256="b", **boston)
            for name in ("pit0", "pit1", "pit2", "pit3"):
                np.savez(folder/f"samples_{name}.npz", segments_sha256="p", **pitt)
            training, validation, table = v2_p2_train.load_pool("A3", folder)
            self.assertEqual((len(training["target"]), len(validation["target"])), (3*5 + 3*4, 5 + 4))
            merged = batch(validation, np.arange(9), table, trim=False)
            own = [batch(boston, np.arange(5), table_b, trim=False), batch(pitt, np.arange(4), table_p, trim=False)]
            torch.testing.assert_close(merged["lanes"], torch.cat([own[0]["lanes"], own[1]["lanes"]]))
            self.assertEqual(table.sha256, dict(boston="b", pittsburgh="p"))
            training, validation, _ = v2_p2_train.load_pool("A1", folder)
            self.assertEqual((len(training["target"]), len(validation["target"])), (15, 5))

    def test_merge_offsets(self):
        tables = {c: SimpleNamespace(points=np.zeros((n, 10, 2)), heading=np.zeros((n, 10)), sha256=c)
                  for c, n in (("boston", 7), ("pittsburgh", 3))}
        merged, offsets = merge_tables(tables)
        self.assertEqual(offsets, dict(boston=0, pittsburgh=7))
        self.assertEqual(len(merged.points), 10)


class Fitting(unittest.TestCase):
    def test_both_heads_train_alike_on_either_path_and_repeat(self):
        training, table = synthetic(n=64, seed=4)
        validation, _ = synthetic(n=32, seed=5)
        for head in ("regression", "diffusion"):
            runs = [v2_p2_train.fit(training, validation, table, head, "route", True, 17, SMALL,
                                    log=lambda line: None, resident_batches=r) for r in (False, True, True)]
            score = "val_ade" if head == "regression" else "val_loss"
            for h, h2 in zip(runs[0][2], runs[1][2]):
                self.assertAlmostEqual(h["train_loss"], h2["train_loss"], places=3)
                self.assertAlmostEqual(h[score], h2[score], places=3)
            for k, v in runs[1][0].items():
                self.assertTrue(torch.equal(v, runs[2][0][k]), (head, k))
            self.assertEqual(runs[1][1], int(np.argmin([h[score] for h in runs[1][2]])))

    def test_plan_errors_report_both_ways_to_plan(self):
        training, table = synthetic(n=32, seed=6)
        state, _, _ = v2_p2_train.fit(training, training, table, "diffusion", "free", False, 37, SMALL, log=lambda line: None)
        from src.models.v2_diffusion import DiffusionPlanner
        model = DiffusionPlanner(16, 1, 2, 0., 1)
        model.load_state_dict(state)
        errors = v2_p2_train.plan_errors(model, "diffusion", training, table, False, 37)
        self.assertEqual(set(errors), {"D1", "D16", "best_of_16_ade"})
        self.assertLessEqual(errors["best_of_16_ade"], errors["D1"]["ade"] + 1e-6)

    def test_diffusion_waits_for_the_data_choice(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(v2_p2_train, "CHOICE", Path(tmp)/"choice.json"):
            with self.assertRaises(SystemExit):
                v2_p2_train.recipe_for("D_route")
            (Path(tmp)/"choice.json").write_text(json.dumps(dict(chosen="A2")))
            self.assertEqual(v2_p2_train.recipe_for("D_free"), "A2")
            self.assertEqual(v2_p2_train.recipe_for("A3"), "A3")


class Choices(unittest.TestCase):
    def test_data_choice_prefers_the_simpler_recipe_within_a_centimetre(self):
        errors = dict(A0=(1.50, 2.00), A1=(1.50, 1.80), A2=(1.40, 1.85), A3=(1.40, 1.79))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with mock.patch.object(v2_p2_dev, "REPLAYS", folder), mock.patch.object(v2_p2_dev, "CHOICE", folder/"c.json"):
                for recipe, (bos, sgp) in errors.items():
                    for seed in (17, 37, 73):
                        for name, value in (("boston", bos), ("singapore", sgp)):
                            np.savez(v2_p2_dev.output(name, recipe, seed), mean_error=np.full(5, value))
                v2_p2_dev.choose_data()
                record = json.loads((folder/"c.json").read_text())
        # Means: A0 1.75, A1 1.65, A2 1.625, A3 1.595. A2 is not within 0.01 m of A3, A1 neither.
        self.assertEqual(record["chosen"], "A3")
        errors["A1"] = (1.50, 1.69)  # mean 1.595: ties A3, and is simpler
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with mock.patch.object(v2_p2_dev, "REPLAYS", folder), mock.patch.object(v2_p2_dev, "CHOICE", folder/"c.json"):
                for recipe, (bos, sgp) in errors.items():
                    for seed in (17, 37, 73):
                        for name, value in (("boston", bos), ("singapore", sgp)):
                            np.savez(v2_p2_dev.output(name, recipe, seed), mean_error=np.full(5, value))
                v2_p2_dev.choose_data()
                self.assertEqual(json.loads((folder/"c.json").read_text())["chosen"], "A1")

    def test_g_rule_needs_every_margin_in_both_cities(self):
        def rows(overlap, off_map, hold_high, error):
            return [("all", "overlap", overlap, 0), ("all", "off_map", off_map, 0), ("hold", "reaches_2m", 0, hold_high),
                    ("all", "mean_error", 0, 0, error)]
        cities = dict(
            boston={"D_route D1": rows(.004, .0, .010, 1.4), "D_route D16": rows(.0, .0, .0, 1.3),
                    "D_free D1": rows(.0, .0, .0, 1.2), "D_free D16": rows(.0, .0, .0, 1.5)},
            singapore={"D_route D1": rows(.0, .005, .015, 1.6), "D_route D16": rows(.006, .0, .0, 1.3),
                       "D_free D1": rows(.0, .0, .016, 1.2), "D_free D16": rows(.0, .0, .0, 1.4)})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"choice.json").write_text(json.dumps(dict(chosen="A0")))
            with mock.patch.object(v2_p2_dev, "RESULTS", folder), mock.patch.object(v2_p2_dev, "SELECTION", folder/"s.json"), \
                    mock.patch.object(v2_p2_dev, "CHOICE", folder/"choice.json"):
                for name, table in cities.items():
                    with v2_p2_dev.report_path(name, "heads").open("w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "difference", "high", "candidate_value"])
                        for candidate, entries in table.items():
                            for cohort, metric, difference, high, *value in entries:
                                w.writerow(["R1", candidate, "all_seeds", cohort, metric, difference, high, value[0] if value else 0])
                                w.writerow(["R1", candidate, "seed_17", cohort, metric, 1, 1, 9])
                v2_p2_dev.choose()
                record = json.loads((folder/"s.json").read_text())
        # D_route D16 fails Singapore overlap, D_free D1 fails Singapore holds; D_route D1 sits on every limit.
        self.assertEqual(record["qualifying"], ["D_route D1", "D_free D16"])
        self.assertEqual(record["chosen"], "D_free D16")

    def test_gate_rule_reads_its_own_report_and_record(self):
        rows = lambda hold_high, error: [("all", "overlap", 0, 0), ("all", "off_map", 0, 0),
                                         ("hold", "reaches_2m", 0, hold_high), ("all", "mean_error", 0, 0, error)]
        cities = dict(boston={"D_route T50": rows(.02, 1.4), "D_route T75": rows(.012, 1.5), "D_route T90": rows(.01, 1.6)},
                      singapore={"D_route T50": rows(.03, 1.6), "D_route T75": rows(.016, 1.6), "D_route T90": rows(.012, 1.7)})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"choice.json").write_text(json.dumps(dict(chosen="A3")))
            with mock.patch.object(v2_p2_dev, "RESULTS", folder), mock.patch.object(v2_p2_dev, "SELECTION", folder/"s.json"), \
                    mock.patch.object(v2_p2_dev, "GATE_SELECTION", folder/"g.json"), \
                    mock.patch.object(v2_p2_dev, "CHOICE", folder/"choice.json"):
                for name, table in cities.items():
                    with v2_p2_dev.report_path(name, "gate").open("w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "difference", "high", "candidate_value"])
                        for candidate, entries in table.items():
                            for cohort, metric, difference, high, *value in entries:
                                w.writerow(["R1", candidate, "all_seeds", cohort, metric, difference, high, value[0] if value else 0])
                v2_p2_dev.choose("gate")
                record = json.loads((folder/"g.json").read_text())
                self.assertFalse((folder/"s.json").exists())
        self.assertEqual(v2_p2_dev.report_path("boston", "gate").name, "v2_p2c_closed_boston.csv")
        self.assertEqual(record["qualifying"], ["D_route T90"])
        self.assertEqual(record["chosen"], "D_route T90")
        self.assertEqual(record["gates"], dict(T50=.5, T75=.75, T90=.9))

    def test_hybrid_rule_reads_its_own_report_and_record(self):
        rows = lambda overlap, error: [("all", "overlap", overlap, 0), ("all", "off_map", 0, 0),
                                       ("hold", "reaches_2m", 0, .01), ("all", "mean_error", 0, 0, error)]
        cities = dict(boston={"D_route HG": rows(.004, 1.5), "D_route HS": rows(.003, 1.6)},
                      singapore={"D_route HG": rows(.006, 1.6), "D_route HS": rows(.001, 1.7)})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"choice.json").write_text(json.dumps(dict(chosen="A3")))
            with mock.patch.object(v2_p2_dev, "RESULTS", folder), \
                    mock.patch.object(v2_p2_dev, "HYBRID_SELECTION", folder/"h.json"), \
                    mock.patch.object(v2_p2_dev, "CHOICE", folder/"choice.json"):
                for name, table in cities.items():
                    with v2_p2_dev.report_path(name, "hybrid").open("w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "difference", "high", "candidate_value"])
                        for candidate, entries in table.items():
                            for cohort, metric, difference, high, *value in entries:
                                w.writerow(["R1", candidate, "all_seeds", cohort, metric, difference, high, value[0] if value else 0])
                v2_p2_dev.choose("hybrid")
                record = json.loads((folder/"h.json").read_text())
        self.assertEqual((record["qualifying"], record["chosen"]), (["D_route HS"], "D_route HS"))
        self.assertEqual(record["hybrids"], dict(HG="gate", HS="switch"))
        self.assertIn("P2d", record["rule"])
        self.assertEqual(v2_p2_dev.pairs("hybrid")[-1], ("D_route HS", "D_route HG"))


if __name__ == "__main__":
    unittest.main()


class Replays(unittest.TestCase):
    def test_regression_and_diffusion_replays_are_saved(self):
        import experiments.v2_dev_replay as p1
        from experiments.round7_mpc import METRICS
        from src.models.v2_diffusion import DiffusionPlanner
        from src.models.v2_planner import RegressionPlanner
        from tests.test_v2_dev_replay import SQUARE
        d, _ = logged(n=4, seed=9)
        d.update(T=np.array([f"{i:02x}" for i in range(4)]), parent=np.array(["a", "a", "b", "b"]))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.savez(folder/"signals.npz", T=d["T"], episode=np.zeros(0, int), frame=np.zeros(0, int),
                     connector=np.zeros(0, int), status=np.zeros(0, str))
            torch.manual_seed(0)
            torch.save(dict(state=RegressionPlanner(16, 1, 2, 0.).state_dict(), head="regression", variant="route",
                            seed=37, config=dict(width=16, layers=1, heads=2, dropout=0.)), folder/"p2_A1_37.pt")
            torch.save(dict(state=DiffusionPlanner(16, 1, 2, 0., 1).state_dict(), head="diffusion", variant="free",
                            seed=17, config=SMALL), folder/"p2_D_free_17.pt")
            torch.save(dict(state=DiffusionPlanner(16, 1, 2, 0., 1).state_dict(), head="diffusion", variant="route",
                            seed=73, config=SMALL), folder/"p2_D_route_73.pt")
            patches = [mock.patch.object(v2_p2_dev, k, v) for k, v in dict(
                load=lambda name: d, signals=lambda name: folder/"signals.npz",
                read_routes=lambda name, d: [(10,), (), (30,), (10, -70)],
                FOLDER=folder, REPLAYS=folder/"replays").items()]
            patches.append(mock.patch.object(p1, "index_for", lambda path, name: (
                (LINES, {1: SQUARE}, [], {}), MapIndex.build(LINES, GROUPS))))

            class Waits:
                """A stand-in for R0's planner, through V1Policy: always plans to stay."""
                def plan(self, mode, pose, raw, actors):
                    return np.zeros((len(pose), 6, 2))
            patches.append(mock.patch.object(v2_p2_dev, "r0_planner", lambda seed, path, d: Waits()))
            for p in patches:
                p.start()
            try:
                (folder/"replays").mkdir()
                jobs = [("A1", 37, None), ("D_free", 17, "D16"), ("D_route", 73, "T75"), ("D_route", 73, "HG")]
                v2_p2_dev.replay(Path("map.gpkg"), "boston", jobs)
                saved = {}
                for model, seed, mode in jobs:
                    with np.load(v2_p2_dev.output("boston", model, seed, mode)) as z:
                        saved[model if mode != "HG" else "hybrid"] = {key: z[key] for key in z}
            finally:
                for p in patches:
                    p.stop()
        for values in saved.values():
            for metric in METRICS:
                self.assertEqual(values[metric].shape, (4,), metric)
                self.assertTrue(np.isfinite(values[metric]).all(), metric)
        self.assertEqual([int(saved[m]["samples"]) for m in ("D_free", "A1", "D_route")], [16, 0, 16])
        self.assertEqual([float(saved[m]["gate"]) for m in ("D_free", "A1", "D_route")], [-1., -1., .75])
        self.assertEqual(str(saved["D_route"]["mode"]), "T75")
        self.assertEqual((str(saved["hybrid"]["mode"]), int(saved["hybrid"]["samples"])), ("HG", 16))
        self.assertGreater(float(saved["hybrid"]["seconds_v1"]), 0)
        self.assertTrue(np.isfinite(saved["hybrid"]["mean_error"]).all())
        self.assertEqual(len(v2_p2_dev.jobs_for("hybrid")), 6)
        self.assertEqual(v2_p2_dev.report_path("singapore", "hybrid").name, "v2_p2d_closed_singapore.csv")
        self.assertEqual(v2_p2_dev.output("boston", "A0", 17).name, "p1_route_17_H2_boston.npz")
        self.assertEqual(v2_p2_dev.output("singapore", "D_route", 73, "D1").name, "p2_D_route_73_D1_H2_singapore.npz")
        self.assertEqual(v2_p2_dev.output("boston", "D_route", 17, "T90").name, "p2_D_route_17_T90_H2_boston.npz")
        self.assertEqual(len(v2_p2_dev.jobs_for("gate")), 9)
        self.assertEqual(v2_p2_dev.jobs_for("heads")[:2], [("D_route", 17, "D1"), ("D_route", 17, "D16")])


class PittsburghData(unittest.TestCase):
    def test_each_part_is_prepared_routed_and_cached_once(self):
        from experiments import v2_cache, v2_pittsburgh, v2_routes
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with mock.patch.object(v2_pittsburgh, "prepare", lambda part, archive: calls.append(("prepare", part))), \
                    mock.patch.object(v2_routes, "main", lambda m, part, a: calls.append(("routes", part))), \
                    mock.patch.object(v2_cache, "main", lambda m, part: calls.append(("cache", part))), \
                    mock.patch.object(v2_p2_dev, "FOLDER", folder), \
                    mock.patch.object(v2_p2_dev, "routes_path", lambda part: folder/f"routes_{part}.npz"):
                v2_p2_dev.prepare_part("pit1", "zip", "map")
                (folder/"routes_pit2.npz").touch()
                (folder/"samples_pit2.npz").touch()
                v2_p2_dev.prepare_part("pit2", "zip", "map")
        self.assertEqual(calls, [("prepare", "pit1"), ("routes", "pit1"), ("cache", "pit1"), ("prepare", "pit2")])
