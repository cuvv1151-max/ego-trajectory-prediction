import unittest

import numpy as np
from matplotlib.path import Path as Polygon

from src.models import mpc
from src.simulation.executor import Pursuit, run_with
from src.simulation.replay import run


def scene(n=3, speed=10., gap=30., car_speed=0.):
    """Ego driving along +x at `speed`; one vehicle `gap` m ahead moving at `car_speed`."""
    times = np.r_[np.arange(-4, 1)*.5, np.arange(1, 61)*.1]
    poses = np.zeros((n, 65, 3))
    poses[:, :, 0] = speed*times
    boxes, offsets = [], [0]
    for i in range(n):
        for j, t in enumerate(times):
            boxes.append([1, gap + car_speed*t + 2.5*(i == 1), 0., 0., 4.5, 1.9])
            offsets.append(len(boxes))
    return dict(poses=poses, times=np.tile(times, (n, 1)), boxes=np.array(boxes), offsets=np.array(offsets))


class Straight:
    def __init__(self, speed):
        self.speed = speed

    def plan(self, mode, pose, raw, actors):
        k = np.arange(1, 7)*.5*self.speed
        return np.stack([np.column_stack([k, np.zeros(6)])]*len(pose))


def road():
    ring = np.array([[-200., -6.], [400., -6.], [400., 6.], [-200., 6.], [-200., -6.]])
    return mpc.Drivable([ring])


class ExecutorTests(unittest.TestCase):
    def test_pursuit_executor_reproduces_the_replay_exactly(self):
        d = scene()
        args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        np.testing.assert_array_equal(run(Straight(10.), "greedy", *args), run_with(Straight(10.), Pursuit(), *args))

    def test_mpc_with_only_the_zero_offset_is_the_pursuit_tracker(self):
        d = scene()
        args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        only = mpc.MPC(road(), mpc.Traffic(d["boxes"], d["offsets"], d["times"]), 100., 10., .5, offsets=[[0., 0.]])
        np.testing.assert_array_equal(run(Straight(10.), "greedy", *args), run_with(Straight(10.), only, *args))

    def test_mpc_brakes_for_a_stopped_vehicle_that_pursuit_hits(self):
        d = scene(gap=40.)
        args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        traffic = mpc.Traffic(d["boxes"], d["offsets"], d["times"])
        base = run(Straight(10.), "greedy", *args)
        safe = run_with(Straight(10.), mpc.MPC(road(), traffic, 100., 1., 0.), *args)
        def touched(trace):
            cars = [d["boxes"][d["offsets"][65*i], 1:6] for i in range(len(trace))]
            return np.array([mpc.overlaps(trace[i], np.broadcast_to(cars[i], (61, 5)), mpc.LENGTH, mpc.WIDTH).any()
                             for i in range(len(trace))])
        self.assertTrue(touched(base).all())
        self.assertFalse(touched(safe).any())

    def test_no_contact_weight_keeps_free_driving_close_to_pursuit(self):
        d = scene(gap=500.)
        args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        traffic = mpc.Traffic(d["boxes"], d["offsets"], d["times"])
        base = run(Straight(10.), "greedy", *args)
        free = run_with(Straight(10.), mpc.MPC(road(), traffic, 100., 10., .5), *args)
        self.assertLess(np.abs(free[:, :, :2]-base[:, :, :2]).max(), 1.)


class HelperTests(unittest.TestCase):
    def test_library_starts_with_the_tracker_command(self):
        lib = mpc.library()
        self.assertEqual(lib.shape, (25, 2))
        np.testing.assert_array_equal(lib[0], [0., 0.])
        self.assertEqual(len({tuple(r) for r in lib}), 25)
        self.assertEqual(len(mpc.GRID), 8)

    def test_traffic_velocity_from_the_older_frame_and_still_when_seen_once(self):
        d = scene(n=2, car_speed=3.)
        d["boxes"][d["offsets"][65+3]:d["offsets"][65+4], 0] = 7
        traffic = mpc.Traffic(d["boxes"], d["offsets"], d["times"])
        ep, box, vel = traffic.at(10)
        np.testing.assert_allclose(vel[ep == 0], [[3., 0.]], atol=1e-9)
        ep0, _, vel0 = traffic.at(0)
        np.testing.assert_allclose(vel0[ep0 == 0], [[3., 0.]], atol=1e-9)
        np.testing.assert_array_equal(vel0[ep0 == 1], [[0., 0.]])
        np.testing.assert_allclose(box[ep == 0, 0], 30. + 3.*1.)

    def test_holes_are_cut_but_never_from_another_polygon(self):
        rng = np.random.default_rng(1)
        outer = np.array([[0, 0], [40, 0], [40, 30], [0, 30], [0, 0]], float)
        hole = np.array([[10, 10], [30, 10], [30, 20], [10, 20], [10, 10]], float)
        patch = np.array([[25, 12], [35, 12], [35, 18], [25, 18], [25, 12]], float)
        rings = [(outer, hole), patch]
        area = mpc.Drivable(rings, resolution=.25)
        pts = rng.uniform([-5, -5], [45, 35], (20000, 2))
        inside = (Polygon(outer).contains_points(pts) & ~Polygon(hole).contains_points(pts)) | Polygon(patch).contains_points(pts)
        agree = area.outside(pts) == ~inside
        edge = np.minimum(np.abs(pts[:, :1]-[0, 40, 10, 30, 25, 35]).min(1), np.abs(pts[:, 1:]-[0, 30, 10, 20, 12, 18]).min(1))
        self.assertTrue(agree[edge > .5].all())
        self.assertGreater(agree.mean(), .98)
        np.testing.assert_array_equal(area.outside(np.array([[15., 15.], [5., 5.], [32., 15.]])), [True, False, False])

    def test_raster_matches_the_polygon_test(self):
        rng = np.random.default_rng(0)
        rings = [np.array([[0, 0], [30, 2], [25, 20], [3, 15], [0, 0]], float),
                 np.array([[40, 5], [60, 5], [60, 9], [40, 9], [40, 5]], float)]
        area = mpc.Drivable(rings, resolution=.25)
        pts = rng.uniform([-5, -5], [65, 25], (20000, 2))
        exact = ~np.any([Polygon(r).contains_points(pts) for r in rings], 0)
        self.assertGreater((area.outside(pts) == exact).mean(), .99)
        self.assertTrue(area.outside(np.array([[1e6, 1e6]]))[0])


if __name__ == "__main__":
    unittest.main()
