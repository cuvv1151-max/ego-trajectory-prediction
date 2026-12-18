import unittest

import numpy as np

from src.datasets.scene_context import Lights, MapIndex
from src.models.mpc import Drivable
from src.models.pdm_closed import FRONT, Path, PDMClosed, Road, brake, centerline, idm, successor
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import Context, run_v2


def straight(x0, x1, y=0., step=5.):
    xs = np.arange(x0, x1 + 1e-9, step)
    return np.column_stack([xs, np.full(len(xs), y)])


LINES = {1: straight(0, 100), -2: straight(100, 110, step=2.), 3: straight(110, 250),
         -4: np.array([[100., 0.], [105., 2.], [110., 6.], [113., 12.]])}
GRAPH = {1: [-4, -2], -2: [3], 3: [], -4: []}
GROUPS = {1: 10, -2: 20, 3: 30, -4: 40}


def road(half=2.5, limits=None):
    ring = np.array([[-20., -half], [270., -half], [270., half], [-20., half]])
    side = np.array([[98., 0.], [118., 0.], [118., 16.], [98., 16.]])
    return Road(LINES, GRAPH, GROUPS, MapIndex.build(LINES, GROUPS), Drivable([ring, side]), limits)


def context(x, speed, cars=(), tick=0):
    """One clip at (x, 0) heading east; cars are (id, x, y, yaw, vx) seen now and 0.5 s before."""
    history = np.column_stack([x - speed*.5*np.arange(4, -1, -1), np.zeros(5), np.zeros(5)])[None]
    times = (np.arange(-4, 1)*.5)[None]
    frames = list(range(tick, tick + 5))
    counts = np.zeros(65, int)
    rows = []
    for j in range(65):
        if j in (frames[-2], frames[-1]):
            for cid, cx, cy, yaw, vx in cars:
                back = .5 if j == frames[-2] else 0.
                rows.append([cid, cx - vx*back, cy, yaw, 4.5, 1.9])
                counts[j] += 1
    boxes = np.array(rows, float).reshape(-1, 6)
    state = np.array([[x, 0., 0., speed, 0., 0.]])
    return Context(tick, state, history, times, frames, boxes, np.r_[0, np.cumsum(counts)])


class Geometry(unittest.TestCase):
    def test_path_projects_and_interpolates(self):
        path = Path(np.array([[0., 0.], [10., 0.], [10., 10.]]), np.array([1, 1, 2]), {1: 0., 2: 10.})
        s, d = path.project(np.array([[5., 1.], [11., 5.]]))
        np.testing.assert_allclose(s, [5., 15.])
        np.testing.assert_allclose(d, [1., -1.])
        xy, heading = path.at(np.array([5., 15., 25.]))
        np.testing.assert_allclose(xy, [[5., 0.], [10., 5.], [10., 15.]])
        np.testing.assert_allclose(heading, [0., np.pi/2, np.pi/2])
        self.assertEqual((path.starts(2), path.starts(5)), (10., None))
        self.assertEqual(Path(path.points, np.array([1, 1, 2])).starts(2), 20.)

    def test_centerline_follows_the_route(self):
        r = road()
        self.assertEqual(successor(r, 1, {20, 30}), -2)
        self.assertEqual(successor(r, 1, {40}), -4)
        self.assertEqual(successor(r, 1, set()), -2)  # the straightest
        path = centerline(r, np.array([20., .3, 0.]), (10, 20, 30))
        self.assertEqual(list(dict.fromkeys(path.keys.tolist())), [1, -2, 3])
        self.assertEqual((path.starts(-2), path.starts(3)), (100., 110.))
        self.assertIsNone(centerline(r, np.array([20., 40., 0.]), (10,)))

    def test_idm_follows_and_stops(self):
        s, v, a = idm(0., 10., 10., [])
        np.testing.assert_allclose(v, 10., atol=1e-6)
        s, v, a = idm(0., 10., 15., [(40., 0.)])
        self.assertLess(s[-1] + FRONT, 40.)
        self.assertLess(v[-1], 5.)
        self.assertTrue(np.all(np.diff(s) >= 0))
        np.testing.assert_allclose(brake(5., 6.)[-1], 5. + 6.**2/6.)


class Planner(unittest.TestCase):
    def test_free_road_accelerates_along_the_lane(self):
        planner = PDMClosed(road())
        plan = planner.plan(context(20., 5.))[0]
        self.assertTrue(np.all(np.diff(plan[:, 0]) > 0))
        self.assertLess(np.abs(plan[:, 1]).max(), .05)
        self.assertGreater(plan[-1, 0], 5.*3)

    def test_standing_car_ahead_stops_the_ego(self):
        planner = PDMClosed(road())
        plan = planner.plan(context(20., 8., cars=[(7, 45., 0., 0., 0.)]))[0]
        self.assertLess(20. + plan[-1, 0] + FRONT, 45. - 4.5/2)

    def test_red_light_stops_before_the_connector(self):
        lights = Lights([0], [4], [2], ["red"])
        planner = PDMClosed(road(), lights=lights, routes=[(10, 20, 30)])
        plan = planner.plan(context(80., 8.))[0]
        self.assertLess(80. + plan[-1, 0] + FRONT, 100.5)
        green = PDMClosed(road(), lights=Lights([0], [4], [2], ["green"]), routes=[(10, 20, 30)])
        self.assertGreater(80. + green.plan(context(80., 8.))[0][-1, 0], 100.)

    def test_offsets_that_leave_the_road_score_zero(self):
        planner = PDMClosed(road(half=1.6))
        planner.plan(context(20., 5.))
        scores = planner.last_scores.reshape(3, 5)
        self.assertTrue((scores[0] > 0).all())
        self.assertTrue((scores[1:] == 0).all())
        planner = PDMClosed(road(half=3.5))
        planner.plan(context(20., 5.))
        self.assertTrue((planner.last_scores > 0).all())

    def test_a_car_cutting_in_makes_fast_proposals_unsafe(self):
        """A car 12 m ahead in the next lane, drifting into the ego's lane at 1.5 m/s sideways."""
        planner = PDMClosed(road(half=3.5))
        c = context(20., 8.)
        cars = context(20., 8., cars=[(7, 32., 3., 0., 6.)])
        boxes = cars.boxes.copy()
        boxes[0, 2] = 3. + .75  # 0.5 s ago it was further left
        cut = planner.plan(Context(cars.tick, cars.state, cars.history, cars.times, cars.frames, boxes, cars.offsets))[0]
        scores = planner.last_scores.reshape(3, 5)
        free = planner.plan(c)[0]
        self.assertLess(scores[0, 0], planner.last_scores.reshape(3, 5)[0, 0])
        # The blocked lane: a slower proposal wins.
        self.assertGreater(int(scores.argmax()) % 5, 0)
        self.assertLess(cut[-1, 0], free[-1, 0] - 1.)

    def test_a_red_light_holds_a_car_whose_front_is_over_the_line(self):
        lights = Lights([0], [4], [2], ["red"])
        planner = PDMClosed(road(), lights=lights, routes=[(10, 20, 30)])
        self.assertLess(planner.plan(context(97.5, 0.))[0][-1, 0], .05)  # front at 101.4, rear at 96.4
        self.assertGreater(planner.plan(context(101.5, 0.))[0][-1, 0], 2.)  # rear bumper past the line

    def test_a_collision_within_two_seconds_brakes_hard(self):
        planner = PDMClosed(road())
        plan = planner.plan(context(20., 10., cars=[(7, 32., 0., 0., 0.)]))[0]
        self.assertEqual(planner.fallbacks["emergency"], 1)
        np.testing.assert_allclose(plan[-1, 0], 10.**2/(2*4.05), atol=1e-6)

    def test_no_lane_brakes_straight_ahead(self):
        planner = PDMClosed(road())
        c = context(20., 6.)
        far = Context(c.tick, c.state, c.history + np.array([0., 40., 0.]), c.times, c.frames, c.boxes, c.offsets)
        plan = planner.plan(far)[0]
        np.testing.assert_allclose(plan[:, 1], 0.)
        np.testing.assert_allclose(plan[-1, 0], 6.**2/6.)
        self.assertEqual(planner.fallbacks["no_lane"], 1)

    def test_closed_loop_runs(self):
        c = context(20., 6., cars=[(7, 70., 0., 0., 3.)])
        poses = c.history.copy()
        times = np.r_[c.times[0], np.arange(1, 61)*.1][None]
        boxes = np.array([[7, 70. + 3*t, 0., 0., 4.5, 1.9] for t in times[0]])
        offsets = np.arange(66)
        trace = run_v2(PDMClosed(road()), Pursuit(), poses, times[:, :5], boxes, offsets)
        self.assertTrue(np.isfinite(trace).all())
        self.assertLess(trace[0, :, 0].max() + FRONT, 70. + 3*6 - 4.5/2 + 1e-6)


if __name__ == "__main__":
    unittest.main()


class Replay(unittest.TestCase):
    def test_both_executors_replay_and_save(self):
        import tempfile
        from pathlib import Path as FilePath
        from unittest import mock
        import experiments.v2_dev_replay as p1
        import src.datasets.route as route
        import src.models.pdm_closed as pdm
        from experiments import v2_p3
        from experiments.round7_mpc import METRICS
        from tests.test_scene_context import LINES as SCENE_LINES
        from tests.test_v2_dev_replay import SQUARE
        from tests.test_v2_policy import GROUPS as SCENE_GROUPS
        from tests.test_v2_samples import logged
        d, _ = logged(n=3, seed=6)
        d.update(T=np.array(["a", "b", "c"]), parent=np.array(["x", "x", "y"]))
        with tempfile.TemporaryDirectory() as folder:
            folder = FilePath(folder)
            np.savez(folder/"signals.npz", T=d["T"], episode=np.zeros(0, int), frame=np.zeros(0, int),
                     connector=np.zeros(0, int), status=np.zeros(0, str))
            graph = {k: [] for k in SCENE_LINES}
            patches = [mock.patch.object(v2_p3, "load", lambda name: d),
                       mock.patch.object(v2_p3, "signals", lambda name: folder/"signals.npz"),
                       mock.patch.object(v2_p3, "read_routes", lambda name, d: [(10,), (), (30,)]),
                       mock.patch.object(v2_p3, "REPLAYS", folder),
                       mock.patch.object(p1, "index_for", lambda path, name: (
                           (SCENE_LINES, {1: SQUARE}, [], graph), MapIndex.build(SCENE_LINES, SCENE_GROUPS))),
                       mock.patch.object(route, "read_groups", lambda path: SCENE_GROUPS),
                       mock.patch.object(pdm, "read_limits", lambda path: {})]
            for p in patches:
                p.start()
            try:
                v2_p3.replay(FilePath("map.gpkg"), "boston", ["pursuit", "H2"])
                saved = {e: dict(np.load(v2_p3.output("boston", e))) for e in ("pursuit", "H2")}
            finally:
                for p in patches:
                    p.stop()
        for values in saved.values():
            self.assertEqual(int(values["plans"]), 36)
            for metric in METRICS:
                self.assertEqual(values[metric].shape, (3,))
                self.assertTrue(np.isfinite(values[metric]).all())
