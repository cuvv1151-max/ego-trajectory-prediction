import unittest

import numpy as np
import torch

from experiments import round7_ppo as r7
from src.simulation.executor import Pursuit, run_with
from tests.test_round7_mpc import Straight, scene


class Fixed:
    """Stand-in for the residual hook that applies a constant pre-tanh action."""

    def __init__(self, u):
        self.u = np.asarray(u, float)

    def __call__(self, state, raw, local, tick):
        return r7.apply(local, np.tile(self.u, (len(state), 1)))


class ResidualTests(unittest.TestCase):
    def test_initial_actor_is_the_identity(self):
        actor = r7.Actor()
        dist = actor(torch.randn(5, r7.OBS))
        np.testing.assert_array_equal(dist.mean.detach().numpy(), 0.)
        np.testing.assert_allclose(dist.stddev.detach().numpy(), .1, rtol=1e-6)
        s, d = r7.squash(np.zeros((3, 2)))
        np.testing.assert_array_equal(s, 1.)
        np.testing.assert_array_equal(d, 0.)

    def test_bounds_and_shape_of_the_residual(self):
        s, d = r7.squash(np.array([[50., -50.], [-50., 50.]]))
        np.testing.assert_allclose(s, [1.25, .8])
        np.testing.assert_allclose(d, [-.5, .5])
        local = np.tile(np.column_stack([np.arange(1, 7)*1., np.zeros(6)]), (1, 1, 1))
        out = r7.apply(local, np.array([[np.arctanh(np.log(1.1)/np.log(1.25)), np.arctanh(.6)]]))
        np.testing.assert_allclose(out[0, :, 0], 1.1*np.arange(1, 7))
        np.testing.assert_allclose(out[0, :, 1], .3*np.arange(1, 7)/6)

    def test_identity_residual_reproduces_the_executor_exactly(self):
        d = scene()
        args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        plain = run_with(Straight(10.), Pursuit(), *args)
        np.testing.assert_array_equal(plain, run_with(Straight(10.), Pursuit(), *args, on_plan=Fixed([0., 0.])))
        faster = run_with(Straight(10.), Pursuit(), *args, on_plan=Fixed([1., 0.]))
        self.assertGreater(faster[0, -1, 0], plain[0, -1, 0])


class RewardTests(unittest.TestCase):
    def test_following_the_log_on_an_empty_road_earns_progress_only(self):
        d = scene(n=2, gap=1e4)
        trace = np.zeros((2, 61, 6))
        trace[:, :, 0] = d["poses"][:, 4:, 0]
        trace[:, :, 3] = 10.
        ring = np.array([[-200., -6.], [1e5, -6.], [1e5, 6.], [-200., 6.], [-200., -6.]])
        r = r7.rewards(trace, d, [ring])
        self.assertEqual(r.shape, (12, 2))
        np.testing.assert_allclose(r, .05*5., atol=1e-9)

    def test_contact_and_departure_are_charged_per_half_second(self):
        d = scene(n=1, gap=1e4)
        trace = np.zeros((1, 61, 6))
        trace[:, :, 0] = d["poses"][:, 4:, 0]
        ring = np.array([[-200., -6.], [25., -6.], [25., 6.], [-200., 6.], [-200., -6.]])
        r = r7.rewards(trace, d, [ring])[:, 0]
        self.assertTrue(np.all(r[:5] > 0) and np.all(r[6:] < -.5))


class DataTests(unittest.TestCase):
    def test_take_keeps_each_episode_boxes(self):
        d = scene(n=4, gap=30.)
        d["boxes"][:, 1] += np.repeat(np.arange(4)*100., 65)
        d.update(T=np.arange(4), parent=np.array(list("abcd")))
        part = r7.take(d, np.array([1, 3]))
        self.assertEqual(len(part["offsets"]), 1+2*65)
        np.testing.assert_allclose(part["boxes"][part["offsets"][65]:part["offsets"][66], 1], 30.+300.+d["times"][0, 0]*0)


if __name__ == "__main__":
    unittest.main()
