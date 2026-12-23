"""python -m unittest discover -s deploy -t .

Needs deploy/requirements.txt, and a C++ compiler as described in deploy/native.py.
"""
import dataclasses
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from deploy import native, report
from deploy.graph import DIRECT, SAMPLES, SEEDS, SINGLE, Direct, Single, export
from src.datasets.scene_context import MapIndex
from src.datasets.v2_samples import logged_context
from src.models.v2_diffusion import choose, sample_rows, start_noise
from src.models.v2_planner import batch
from src.simulation import v2_lazy
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import run_v2
from tests.test_scene_context import LINES
from tests.test_v2_diffusion import trained_a_little
from tests.test_v2_lazy import PerClip
from tests.test_v2_policy import GROUPS
from tests.test_v2_samples import logged

READY = all(importlib.util.find_spec(name) for name in ("onnx", "onnxscript", "onnxruntime"))
CLOSE = 1e-4  # metres


def scenes(seed=3):
    """A small trained model, 48 scenes of which one has no vehicle and one no lane, and PyTorch's plans."""
    model, samples, table = trained_a_little(seed)
    samples = dict(samples, agent_mask=samples["agent_mask"].copy(), segments=samples["segments"].copy())
    samples["agent_mask"][0], samples["segments"][1] = False, -1
    keys = [(seed, i, 0) for i in range(len(samples["speed"]))]
    return model, samples, table, keys, sample_rows(model, samples, table, True, keys, SAMPLES)


def single(samples, table, i, noise):
    """The inputs of the single graph for scene i."""
    b = {k: v[0] for k, v in batch(samples, np.array([i]), table).items()}
    used = dict(agents=b["agent_mask"], lanes=b["lane_mask"], lane_flags=b["lane_mask"])
    b = dict({k: v[used[k]] if k in used else v for k, v in b.items()}, speed=b["speed"][None], noise=noise)
    return [b[k] for k in SINGLE]


class Graphs(unittest.TestCase):
    def test_both_graphs_sample_as_the_planner_does(self):
        model, samples, table, keys, expected = scenes()
        noise = torch.from_numpy(start_noise(keys, SAMPLES))
        with torch.no_grad():
            b = dict(batch(samples, np.arange(48), table), noise=noise)
            np.testing.assert_allclose(Direct(model)(*(b[k] for k in DIRECT)), expected, atol=CLOSE)
            graph = Single(model)
            for i in range(48):
                np.testing.assert_allclose(graph(*single(samples, table, i, noise[i])), expected[i], atol=CLOSE)


@unittest.skipUnless(READY, "needs deploy/requirements.txt")
class Outside(unittest.TestCase):
    """The same plans from ONNX Runtime and from C++."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        cls.model, cls.samples, cls.table, cls.keys, cls.expected = scenes()
        cls.single = export(cls.model, cls.folder/"single.onnx", seed=3)
        cls.direct = export(cls.model, cls.folder/"direct.onnx", direct=True)
        cls.build = native.build()

    def test_onnx_runtime(self):
        import onnxruntime
        run = lambda path, names, values: onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, dict(zip(names, (v.numpy() for v in values))))[0]
        noise = torch.from_numpy(start_noise(self.keys, SAMPLES))
        b = dict(batch(self.samples, np.arange(48), self.table), noise=noise)
        np.testing.assert_allclose(run(self.direct, DIRECT, [b[k] for k in DIRECT]), self.expected, atol=CLOSE)
        for i in range(4):
            np.testing.assert_allclose(run(self.single, SINGLE, single(self.samples, self.table, i, noise[i])),
                                       self.expected[i], atol=CLOSE)

    def test_models_know_their_origin_and_hold_no_local_paths(self):
        import onnx
        proto = onnx.load(self.single)
        self.assertEqual({p.key: p.value for p in proto.metadata_props}, dict(seed="3"))
        self.assertNotIn(b"v2_diffusion.py", self.single.read_bytes())

    def test_library(self):
        planner = native.Planner(self.single, 2, self.build)
        a, noise = native.arrays(self.samples), start_noise(self.keys, SAMPLES)
        for i in range(48):
            plans, best = planner.plan(a, i, self.table, noise[i])
            np.testing.assert_allclose(plans, self.expected[i], atol=CLOSE)
            np.testing.assert_allclose(plans[best], choose(self.expected[i:i + 1])[0], atol=CLOSE)
        np.testing.assert_allclose(planner.rows(self.samples, self.table, self.keys), choose(self.expected), atol=CLOSE)

    def test_program(self):
        native.write_scenes(self.folder/"scenes", self.samples, self.table, self.keys, SAMPLES)
        run = subprocess.run([self.build/native.PROGRAM, "--runtime", native.runtime(), "--model", self.single,
                              "--scenes", self.folder/"scenes", "--out", self.folder/"out", "--rounds", "2"],
                             check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(run.stdout)["calls"], 48)
        np.testing.assert_allclose(np.load(self.folder/"out/plans.npy"), self.expected, atol=CLOSE)
        np.testing.assert_allclose(np.load(self.folder/"out/chosen.npy"), choose(self.expected), atol=CLOSE)

    def test_errors_come_back_as_text(self):
        with self.assertRaisesRegex(RuntimeError, "missing.onnx"):
            native.Planner(self.folder/"missing.onnx", 1, self.build)
        planner = native.Planner(self.single, 1, self.build)
        wrong = dict(self.samples, segments=np.full_like(self.samples["segments"], 10**6))
        with self.assertRaisesRegex(RuntimeError, "segment 1000000 is not in the table"):
            planner.rows(wrong, self.table, self.keys)
        run = subprocess.run([self.build/native.PROGRAM, "--model", self.single], capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stderr.strip()), (1, "ego_planner: --runtime is missing"))

    def test_closed_loop(self):
        index = MapIndex.build(LINES, GROUPS)
        d, _ = logged(n=6, seed=8)
        routes = [(10,), (), (30, -70), (10, 30), (-70,), (10,)]
        base = logged_context(d, 10)
        state = base.state.copy()
        state[:, 3] = [0., .3, .7, 2., .66, 5.]
        start = dataclasses.replace(base, state=state)
        original = v2_lazy.sample_rows
        self.addCleanup(setattr, v2_lazy, "sample_rows", original)
        native.install()
        native.install()
        make = lambda model: v2_lazy.LazyHybrid(PerClip(), model, index, routes=routes, seed=37)
        planner = native.Planner(self.single, 1, self.build)
        with torch.no_grad():
            np.testing.assert_allclose(make(planner).plan(start), make(self.model).plan(start), atol=CLOSE)
        inputs = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        np.testing.assert_allclose(run_v2(make(planner), Pursuit(), *inputs),
                                   run_v2(make(self.model), Pursuit(), *inputs), atol=1e-3)


class Rules(unittest.TestCase):
    def test_same_plans(self):
        def rows(gap=1e-5, other=0, seeds=SEEDS):
            return [dict(seed=str(s), city=c, implementation=name, scenes="1000", max_gap_m=str(gap),
                         other_choice=str(other)) for s in seeds for c in report.CITIES for name in ("direct", "cpp")]
        self.assertTrue(report.same_plans(rows())["passed"])
        self.assertTrue(report.same_plans(rows(other=1))["passed"])    # 6 of 6,000
        self.assertFalse(report.same_plans(rows(other=2))["passed"])
        self.assertFalse(report.same_plans(rows(gap=.0011))["passed"])
        self.assertFalse(report.same_plans(rows(seeds=SEEDS[:2]))["passed"])

    def test_same_replays(self):
        def rows(**wrong):
            return [dict(city=c, seed=str(s), metric=m, difference=str(wrong.get(f"{c}_{m}", 0.)))
                    for c in report.CITIES for s in SEEDS for m in ("mean_error", "overlap", "off_map")]
        self.assertTrue(report.same_replays(rows())["passed"])
        self.assertTrue(report.same_replays(rows(boston_mean_error=.008))["passed"])  # .004 over the two cities
        self.assertFalse(report.same_replays(rows(boston_mean_error=-.011))["passed"])
        self.assertFalse(report.same_replays(rows(singapore_overlap=.0011))["passed"])
        self.assertFalse(report.same_replays(rows(boston_off_map=-.0011))["passed"])

    def test_faster_needs_every_round(self):
        def rows(cpp):
            return [dict(implementation=name, threads="2", round=str(r), p50_ms=str(ms))
                    for r, pair in enumerate(cpp) for name, ms in (("torch", 16.), ("cpp", pair))]
        self.assertTrue(report.faster(rows([7., 7.5, 8.]))["passed"])
        self.assertFalse(report.faster(rows([7., 7.5, 8.1]))["passed"])


if __name__ == "__main__":
    unittest.main()
