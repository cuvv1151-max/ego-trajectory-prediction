import unittest

import numpy as np
import torch

from src.datasets.scene_context import MapIndex
from src.datasets.v2_samples import build, logged_context
from src.models.v2_diffusion import DiffusionPlanner, alpha_bar, choose, gated, hybrid, medoid, sample_rows, start_noise
from src.models.v2_planner import batch
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import run_v2
from src.simulation.v2_policy import HybridPlanner, V2Planner
from tests.test_scene_context import LINES
from tests.test_v2_planner import synthetic
from tests.test_v2_policy import GROUPS
from tests.test_v2_samples import logged


def trained_a_little(seed=0):
    """A small model whose output is no longer zero, so tests see real denoising."""
    torch.manual_seed(seed)
    samples, table = synthetic(n=48, seed=seed)
    model = DiffusionPlanner(16, 1, 2, 0., 1)
    model.set_scale(samples["target"])
    optimiser = torch.optim.Adam(model.parameters(), 1e-2)
    b, target = batch(samples, np.arange(48), table), torch.from_numpy(samples["target"])
    for _ in range(5):
        loss = model.loss(b, target).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model.eval(), samples, table


class Schedule(unittest.TestCase):
    def test_signal_falls_from_one_to_almost_zero(self):
        a = alpha_bar(torch.linspace(0, 1, 11))
        self.assertAlmostEqual(float(a[0]), 1., places=6)
        self.assertLess(float(a[-1]), 1e-4)
        self.assertTrue(bool((a[1:] < a[:-1]).all()))


class Sampling(unittest.TestCase):
    def test_noise_is_fixed_by_its_key_and_one_sample_is_the_first_of_sixteen(self):
        keys = [(17, 3, 5), (17, 4, 5), (37, 3, 5)]
        many, one = start_noise(keys, 16), start_noise(keys, 1)
        np.testing.assert_array_equal(many[:, :1], one)
        np.testing.assert_array_equal(many, start_noise(keys, 16))
        self.assertFalse(np.allclose(many[0], many[1]) or np.allclose(many[0], many[2]))

    def test_untrained_model_returns_the_mean_plan(self):
        """Output layers start at zero, so every sample denoises to the training mean."""
        samples, table = synthetic(n=6, seed=1)
        model = DiffusionPlanner(16, 1, 2, 0., 1)
        model.set_scale(samples["target"])
        plans = sample_rows(model, samples, table, True, [(1, i, 0) for i in range(6)], 4)
        np.testing.assert_allclose(plans, np.broadcast_to(samples["target"].mean(0), plans.shape), atol=1e-5)

    def test_plans_are_repeatable_and_keep_sample_order(self):
        model, samples, table = trained_a_little()
        keys = [(17, i, 0) for i in range(48)]
        whole = sample_rows(model, samples, table, True, keys, 3, size=7)
        np.testing.assert_array_equal(whole, sample_rows(model, samples, table, True, keys, 3, size=7))
        one = sample_rows(model, {k: v[5:6] for k, v in samples.items()}, table, True, keys[5:6], 3)
        np.testing.assert_allclose(whole[5:6], one, atol=1e-5)
        other = sample_rows(model, samples, table, True, [(37, i, 0) for i in range(48)], 3)
        self.assertGreater(np.abs(whole - other).max(), 1e-4)

    def test_go_threshold_picks_the_group_then_its_medoid(self):
        """Ten of sixteen samples go (3, 4, ..., 12 m); six wait (0, 0.2, ..., 1 m)."""
        ends = np.r_[np.arange(3., 13.), np.arange(6)*.2]
        plans = np.zeros((3, 16, 6, 2), np.float32)
        plans[..., 0] = ends[None, :, None]*np.linspace(1/6, 1, 6)
        speed = np.array([0., .5, 1.])
        middle_go, middle_wait = 7., .4   # medoids of the going and of the waiting samples
        for threshold, expected in ((.5, middle_go), (.625, middle_go), (.75, middle_wait), (.9, middle_wait)):
            plan = gated(plans, speed, threshold, chunk=2)
            np.testing.assert_allclose(plan[:2, -1, 0], expected, err_msg=str(threshold))
            np.testing.assert_allclose(plan[2], choose(plans[2:])[0])  # moving: the medoid of all sixteen

    def test_go_threshold_with_one_group_only(self):
        plans = np.zeros((2, 16, 6, 2), np.float32)
        plans[0, :, -1, 0] = np.linspace(3, 6, 16)    # all go
        plans[1, :, -1, 0] = np.linspace(0, 1.5, 16)  # all wait
        for threshold in (.5, .9):
            plan = gated(plans, np.zeros(2), threshold)
            np.testing.assert_allclose(plan, choose(plans))

    def test_hybrid_lets_v1_decide_below_two_thirds_of_a_metre_per_second(self):
        """Ten samples go (3 to 12 m), six wait (0 to 1 m). v1 either goes (5 m) or waits (0.5 m)."""
        ends = np.r_[np.arange(3., 13.), np.arange(6)*.2]
        plans = np.zeros((4, 16, 6, 2), np.float32)
        plans[..., 0] = ends[None, :, None]*np.linspace(1/6, 1, 6)
        start = np.zeros((4, 6, 2), np.float32)
        start[[0, 2], :, 0] = np.linspace(5/6, 5, 6)
        start[[1, 3], :, 0] = np.linspace(.5/6, .5, 6)
        speed = np.array([0., .5, 1., 2.])
        plan = hybrid(start, plans, speed, "gate")
        np.testing.assert_allclose(plan[:2, -1, 0], [7., .4])  # medoid of the going, then of the waiting
        np.testing.assert_allclose(plan[2:], choose(plans[2:]))  # moving: the medoid of all sixteen
        plan = hybrid(start, plans, speed, "switch")
        np.testing.assert_allclose(plan[:2], start[:2])
        np.testing.assert_allclose(plan[2:], choose(plans[2:]))

    def test_hybrid_falls_back_to_v1_when_no_sample_agrees(self):
        plans = np.zeros((2, 16, 6, 2), np.float32)
        plans[0, :, -1, 0] = np.linspace(3, 6, 16)    # all go, v1 waits
        plans[1, :, -1, 0] = np.linspace(0, 1.5, 16)  # all wait, v1 goes
        start = np.zeros((2, 6, 2), np.float32)
        start[1, -1, 0] = 4.
        np.testing.assert_allclose(hybrid(start, plans, np.zeros(2), "gate"), start)
        with self.assertRaises(AssertionError):
            hybrid(start, plans, np.zeros(2), "both")

    def test_medoid_picks_the_central_sample(self):
        offsets = torch.tensor([0., 10., 4., 5., 6.])
        plans = torch.zeros(2, 5, 6, 2)
        plans[0, :, :, 0] = offsets[:, None]
        plans[1, :, :, 1] = -offsets[:, None]
        self.assertTrue(torch.equal(medoid(plans)[:, 0], torch.tensor([[5., 0.], [0., -5.]])))
        many = plans.numpy()
        np.testing.assert_array_equal(choose(many[:, :1]), many[:, 0])
        np.testing.assert_array_equal(choose(many, chunk=1), medoid(plans).numpy())


class Replay(unittest.TestCase):
    def test_replay_planner_draws_what_the_samples_would(self):
        model, _, _ = trained_a_little(2)
        index = MapIndex.build(LINES, GROUPS)
        d, _ = logged(n=5, seed=7)
        routes = [(10,), (), (30, -70), (10, 30), (-70,)]
        for k in (1, 16):
            planner = V2Planner(model, index, routes=routes, chunk=2, samples=k, seed=37)
            plan = planner.plan(logged_context(d, 10))
            samples = build(d, index, routes=routes, ticks=(10,))
            many = sample_rows(model, samples, index, True, [(37, i, 10) for i in range(5)], k)
            np.testing.assert_allclose(plan, choose(many), atol=1e-5)
        planner = V2Planner(model, index, routes=routes, chunk=2, samples=16, seed=37, gate=.75)
        plan = planner.plan(logged_context(d, 10))
        np.testing.assert_allclose(plan, gated(many, samples["speed"], .75), atol=1e-5)
        class Fixed:
            """A stand-in for v1's planner: goes in clips 0 and 2, waits in the others."""
            calls = 0

            def plan(self, context):
                Fixed.calls += 1
                out = np.zeros((len(context.state), 6, 2))
                out[[0, 2], :, 0] = np.linspace(1, 6, 6)
                return out
        for mode in ("gate", "switch"):
            planner = HybridPlanner(Fixed(), V2Planner(model, index, routes=routes, chunk=2, samples=16, seed=37), mode)
            plan = planner.plan(logged_context(d, 10))
            np.testing.assert_allclose(plan, hybrid(Fixed().plan(logged_context(d, 10)), many, samples["speed"], mode),
                                       atol=1e-5)
        trace = run_v2(HybridPlanner(Fixed(), V2Planner(model, index, routes=routes, samples=4, seed=17), "gate"),
                       Pursuit(), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        self.assertTrue(np.isfinite(trace).all())
        self.assertGreater(Fixed.calls, 12)
        trace = run_v2(V2Planner(model, index, routes=routes, samples=4, seed=17), Pursuit(),
                       d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        self.assertEqual(trace.shape, (5, 61, 6))
        self.assertTrue(np.isfinite(trace).all())


class Modes(unittest.TestCase):
    def test_two_futures_stay_apart(self):
        """One scene, two equally common futures: wait, or go at 4 m/s. Regression would plan the
        average, a creep to 6 m; the diffusion head should draw plans near one future or the other."""
        torch.manual_seed(0)
        samples, table = synthetic(n=1, seed=3)
        n = 256
        scene = {k: np.repeat(v, n, 0) for k, v in samples.items()}
        go = np.stack([4*.5*np.arange(1, 7), np.zeros(6)], -1).astype(np.float32)
        scene["target"] = np.where((np.arange(n) % 2 == 0)[:, None, None], go, 0*go).astype(np.float32)
        model = DiffusionPlanner(32, 1, 2, 0., 2)
        model.set_scale(scene["target"])
        optimiser = torch.optim.Adam(model.parameters(), 3e-3)
        b, target = batch(scene, np.arange(n), table), torch.from_numpy(scene["target"])
        for _ in range(400):
            loss = model.loss(b, target).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        plans = sample_rows(model.eval(), {k: v[:1] for k, v in scene.items()}, table, True, [(5, 0, 0)], 64)[0]
        final = plans[:, -1, 0]
        near = (np.abs(final) < 2) | (np.abs(final - 12) < 2)
        self.assertGreater(near.mean(), .8)
        self.assertGreater((final > 6).mean(), .2)
        self.assertGreater((final < 6).mean(), .2)


if __name__ == "__main__":
    unittest.main()
