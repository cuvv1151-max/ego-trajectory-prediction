import csv
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import v2_p5
from src.datasets.scene_context import Lights, MapIndex, frame_rows
from src.datasets.v2_samples import logged_context
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import run_v2
from src.simulation.v2_lazy import LazyHybrid, Rows, subset
from src.simulation.v2_policy import HybridPlanner, V2Planner
from tests.test_scene_context import LINES
from tests.test_v2_diffusion import trained_a_little
from tests.test_v2_policy import GROUPS
from tests.test_v2_samples import logged


class PerClip:
    """A stateless stand-in for R0's planner: each clip's plan depends on its own history only."""
    def plan(self, context):
        reach = 1 + 3*np.abs(np.sin(context.history[:, -1, 0]))
        return np.stack([np.linspace(reach/6, reach, 6), np.zeros((6, len(reach)))], -1).transpose(1, 0, 2)


class Subsets(unittest.TestCase):
    def test_subset_keeps_each_clips_boxes(self):
        d, _ = logged(n=5, seed=2)
        context = logged_context(d, 15)
        rows = np.array([3, 0, 4])
        sub = subset(context, rows)
        self.assertEqual(len(sub.state), 3)
        for j, i in enumerate(rows):
            for frame in sub.frames:
                np.testing.assert_array_equal(frame_rows(sub, j, frame), frame_rows(context, i, frame))
        empty = subset(context, [])
        self.assertEqual((len(empty.state), len(empty.offsets)), (0, 1))

    def test_rows_read_lights_of_the_original_clips(self):
        lights = Lights([4, 1], [4, 4], [7, 7], ["red", "green"])
        rows = Rows(lights, np.array([4, 1]))
        self.assertEqual([rows.at(0, 4, 7), rows.at(1, 4, 7)], [1, 2])


class Lazy(unittest.TestCase):
    def test_lazy_plans_are_gs_plans(self):
        model, _, _ = trained_a_little(5)
        index = MapIndex.build(LINES, GROUPS)
        d, _ = logged(n=6, seed=8)
        routes = [(10,), (), (30, -70), (10, 30), (-70,), (10,)]
        base = logged_context(d, 10)
        state = base.state.copy()
        state[:, 3] = [0., .3, .7, 2., .66, 5.]
        context = dataclasses.replace(base, state=state)
        g = HybridPlanner(PerClip(), V2Planner(model, index, routes=routes, samples=16, seed=37), "switch")
        lazy = LazyHybrid(PerClip(), model, index, routes=routes, seed=37)
        np.testing.assert_allclose(lazy.plan(context), g.plan(context), atol=1e-5)
        self.assertGreater(lazy.seconds_v1, 0)
        self.assertGreater(lazy.seconds_model, 0)
        a = run_v2(g, Pursuit(), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        b = run_v2(LazyHybrid(PerClip(), model, index, routes=routes, seed=37), Pursuit(),
                   d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        np.testing.assert_allclose(a, b, atol=1e-4)


class Decision(unittest.TestCase):
    def test_rule_needs_budget_margins_and_g_error(self):
        def write(folder, name, overlap, error):
            with (folder/f"v2_p5_closed_{name}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["reference", "candidate", "seeds", "cohort", "metric", "difference", "high", "candidate_value"])
                for cohort, metric, difference, high, value in (("all", "overlap", overlap, 0, 0), ("all", "off_map", 0, 0, 0),
                                                                ("hold", "reaches_2m", 0, .01, 0), ("all", "mean_error", 0, 0, error)):
                    w.writerow(["R1", "D_route HL", "all_seeds", cohort, metric, difference, high, value])
        for lazy_median, overlap, errors, expected in ((40., .001, (1.51, 1.76), "lazy G is G's implementation"),
                                                       (60., .001, (1.51, 1.76), "G keeps its frozen implementation"),
                                                       (40., .006, (1.51, 1.76), "G keeps its frozen implementation"),
                                                       (40., .001, (1.52, 1.76), "G keeps its frozen implementation")):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder/"lat.json").write_text(json.dumps(dict(budget_ms=51.07, G_lazy=dict(median=lazy_median, p99=60.))))
                (folder/"sel.json").write_text(json.dumps(dict(candidates={"D_route HS": dict(two_city_mean=1.632)})))
                (folder/"choice.json").write_text(json.dumps(dict(chosen="A3")))
                for name, error in zip(("boston", "singapore"), errors):
                    write(folder, name, overlap, error)
                with mock.patch.object(v2_p5, "RESULTS", folder), mock.patch.object(v2_p5, "LATENCY", folder/"lat.json"), \
                        mock.patch.object(v2_p5, "SELECTION", folder/"sel.json"), \
                        mock.patch.object(v2_p5, "DECISION", folder/"dec.json"), \
                        mock.patch("experiments.v2_p2_dev.CHOICE", folder/"choice.json"):
                    v2_p5.decide()
                    record = json.loads((folder/"dec.json").read_text())
            self.assertEqual(record["decision"], expected, (lazy_median, overlap, errors))

    def test_agreement_counts_identical_clips(self):
        g = dict(mean_error=np.array([1., 2., 3.]), overlap=np.array([0., 1., 0.]))
        lazy = dict(mean_error=np.array([1., 2.00001, 3.1]), overlap=np.array([0., 1., 0.]))
        out = v2_p5.agreement(lazy, g)
        self.assertAlmostEqual(out["exact"], 1/3)
        self.assertAlmostEqual(out["within_1e4"], 2/3)


if __name__ == "__main__":
    unittest.main()
