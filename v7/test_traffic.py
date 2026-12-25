"""Tests of the reacting vehicles on invented roads. No data, map or model needed."""
import importlib.util
import unittest

import numpy as np

from src.models import mpc
from src.models.bicycle import CENTER, LENGTH, intersects
from src.models.mpc_hold import Traffic as Seen
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import FRAMES, TICKS, run_v2
from v7.traffic import NOW, STEPS, Driver, Reacting, Tracks, Traffic, ego_box, touch

T = np.r_[-2., -1.5, -1., -.5, np.arange(STEPS)*.1]


def straight(x0, speed, y=0., yaw=0., until=6., since=-2., ident=1, size=(4.6, 1.9)):
    """A vehicle at constant speed: one row (id, x, y, yaw, length, width) per frame in which it is recorded."""
    d = x0+speed*T
    rows = np.column_stack([np.full(FRAMES, ident), d*np.cos(yaw)-y*np.sin(yaw), d*np.sin(yaw)+y*np.cos(yaw),
                            np.full(FRAMES, yaw), np.full(FRAMES, size[0]), np.full(FRAMES, size[1])])
    rows[(T > until+1e-9) | (T < since-1e-9)] = np.nan
    return rows


def clips(*vehicles, speed=10.):
    """A replay cache with one clip per list of vehicles; the recorded ego drives along y = 0 at a constant speed."""
    boxes, counts = [], []
    for tracks in vehicles:
        for j in range(FRAMES):
            rows = [v[j] for v in tracks if np.isfinite(v[j, 1])]
            boxes += rows
            counts.append(len(rows))
    n = len(vehicles)
    poses = np.tile(np.column_stack([speed*T, np.zeros((FRAMES, 2))]), (n, 1, 1))
    return dict(boxes=np.array(boxes).reshape(-1, 6), offsets=np.r_[0, np.cumsum(counts)], poses=poses, times=np.tile(T, (n, 1)))


def states(x, speed, y=0., yaw=0.):
    """Ego states [rear x, y, yaw, speed, steering, acceleration] of one clip at the 61 frames."""
    x, speed = np.broadcast_to(x, STEPS), np.broadcast_to(speed, STEPS)
    return np.column_stack([x, np.full(STEPS, y), np.full(STEPS, yaw), speed, np.zeros((STEPS, 2))])[None]


def play(d, ego, driver=Driver()):
    traffic = Traffic(d, driver)
    for j in range(STEPS-1):
        traffic.step(j, ego[:, j])
    return traffic


def track(traffic, ident, clip=0):
    """The live rows of one vehicle from t = 0 on, NaN where it is not there."""
    boxes, offsets = traffic.rows()
    out = np.full((STEPS, 5), np.nan)
    for j in range(STEPS):
        k = clip*FRAMES+NOW+j
        rows = boxes[offsets[k]:offsets[k+1]]
        rows = rows[rows[:, 0] == ident]
        if len(rows):
            out[j] = rows[0, 1:]
    return out


def stopped(at=0.):
    return states(at, 0.)


class Boxes(unittest.TestCase):
    def test_touch_agrees_with_the_locked_tests(self):
        rng = np.random.default_rng(0)
        n = 4000
        ego = np.column_stack([rng.uniform(-4, 4, (n, 2)), rng.uniform(-4, 4, n), np.zeros((n, 3))])
        other = np.column_stack([rng.uniform(-4, 4, (n, 2)), rng.uniform(-4, 4, n), rng.uniform(1, 9, n), rng.uniform(.5, 3, n)])
        want = intersects(ego[:, :3], other)
        np.testing.assert_array_equal(touch(ego_box(ego), other), want)
        np.testing.assert_array_equal(touch(other, ego_box(ego)), want)
        self.assertTrue(.2 < want.mean() < .95)


class Recording(unittest.TestCase):
    def test_paths_and_speeds(self):
        d = clips([straight(-20, 8., y=1.), straight(5., 0., y=4., ident=2), straight(30, 3., yaw=.5, since=1., until=4., ident=3)])
        tr = Tracks(d["boxes"], d["offsets"], d["times"])
        np.testing.assert_allclose(tr.end, [48., 0., 9.], atol=1e-9)
        np.testing.assert_allclose(tr.speed[0], 8., atol=1e-9)
        np.testing.assert_allclose(tr.accel[0], 0., atol=1e-9)
        self.assertEqual((tr.first[2], tr.last[2]), (10, 40))
        np.testing.assert_allclose(tr.place(np.array([0, 2]), np.array([12.3, 4.])),
                                   [[-7.7, 1., 0.], [(33+4)*np.cos(.5), (33+4)*np.sin(.5), .5]], atol=1e-9)

    def test_jitter_of_a_standing_vehicle_is_not_a_path(self):
        rng = np.random.default_rng(1)
        car = straight(12., 0.)
        car[:, 1:3] += rng.normal(0, .05, (FRAMES, 2))
        d = clips([car])
        self.assertLess(Tracks(d["boxes"], d["offsets"], d["times"]).end[0], .5)

    def test_gaps_are_bridged_but_not_shown(self):
        car = straight(-30., 5.)
        car[20:25] = np.nan
        d = clips([car])
        tr = Tracks(d["boxes"], d["offsets"], d["times"])
        np.testing.assert_allclose(tr.box[0, :, 0], -30+5*T[NOW:], atol=1e-9)
        traffic = play(d, states(10*T[NOW:], 10.))
        self.assertTrue(np.isnan(track(traffic, 1)[16:21]).all())

    def test_a_vehicle_twice_in_a_frame_is_refused(self):
        d = clips([straight(-20, 8.), straight(5, 8.)])
        with self.assertRaises(ValueError):
            Tracks(d["boxes"], d["offsets"], d["times"])


class Reaction(unittest.TestCase):
    def assert_later_than_recorded(self, traffic, ident, x0, speed):
        x = track(traffic, ident)[:, 0]
        x = x[np.isfinite(x)]
        self.assertTrue((np.diff(x) >= -1e-9).all())
        self.assertTrue((x <= x0+speed*T[NOW:][:len(x)]+1e-9).all())

    def test_nobody_reacts_to_an_ego_that_keeps_its_place(self):
        d = clips([straight(-18, 10.), straight(25., 10., ident=2), straight(-40, 14., y=3.5, ident=3)])
        traffic = play(d, states(10*T[NOW:], 10.))
        self.assertTrue(traffic.untouched)
        self.assertIs(traffic.rows()[0], d["boxes"])

    def test_the_vehicle_behind_stops_for_a_stopped_ego(self):
        d = clips([straight(-18, 10.), straight(25., 10., ident=2), straight(-40, 14., y=3.5, ident=3)])
        recorded, live = play(d, stopped(), None), play(d, stopped())
        rear = CENTER-LENGTH/2
        x = track(recorded, 1)[:, 0]+2.3
        self.assertGreater(x[-1], rear)  # drives through the ego vehicle in the recording
        x = track(live, 1)[:, 0]+2.3
        self.assertLess(x[-1], rear)
        self.assertGreater(x[-1], rear-4.)
        self.assert_later_than_recorded(live, 1, -18, 10.)
        self.assertLessEqual(live.braking.max(), 8.+1e-9)
        for ident in (2, 3):  # ahead, and in the next lane
            np.testing.assert_array_equal(track(live, ident), track(recorded, ident))
        np.testing.assert_array_equal(live.reacted, [True, False, False])

    def test_the_vehicle_behind_that_one_stops_too(self):
        d = clips([straight(-18, 10.), straight(-36, 10., ident=2)])
        traffic = play(d, stopped())
        first, second = track(traffic, 1)[:, 0], track(traffic, 2)[:, 0]
        self.assertTrue(traffic.reacted.all())
        self.assertTrue((first-second > 4.6).all())

    def test_a_crossing_vehicle_stops_before_an_ego_on_its_path(self):
        d = clips([straight(-35, 10., yaw=np.pi/2, y=-1.)])  # northwards along x = 1
        x = track(play(d, stopped()), 1)
        self.assertLess(x[-1, 1]+2.3, -1.)  # front bumper short of the ego's side
        self.assertGreater(track(play(d, stopped(), None), 1)[-1, 1], 1.)

    def test_reaction_time_delays_the_braking(self):
        d = clips([straight(-22, 10.)])
        quick, slow = play(d, stopped()), play(d, stopped(), Driver(reaction=8))
        a, b = track(quick, 1)[:, 0], track(slow, 1)[:, 0]
        first = lambda x: int(np.argmax(x < -22+10*T[NOW:]-1e-6))
        self.assertEqual(first(b)-first(a), 8)
        self.assertGreater(slow.braking.max(), quick.braking.max())

    def test_it_rejoins_its_recording_once_the_way_is_free(self):
        d = clips([straight(-22, 6.)])
        ego = states(0., 0.)
        ego[0, 12:, 1] = 30.  # the ego vehicle is gone after 1.2 s
        t = T[NOW:]
        d["boxes"][NOW:, 1] = -22+np.where(t < 3., 6*t, 18+1.5*(t-3))  # and the recorded vehicle slows down
        traffic = play(d, ego)
        self.assertTrue(traffic.reacted[0])
        self.assertTrue(traffic.recorded[0])
        self.assertGreater(traffic.lag[0], .1)
        np.testing.assert_array_equal(track(traffic, 1)[-1], d["boxes"][-1, 1:])

    def test_a_held_vehicle_outlives_its_recording_until_its_path_ends(self):
        d = clips([straight(-20, 10., until=2.)])  # its recording ends at x = 0
        ego = states(0., 0.)
        ego[0, 20:, 1] = 30.
        traffic = play(d, ego)
        x = track(traffic, 1)[:, 0]
        self.assertTrue(np.isfinite(x[21:30]).all())  # still there, where the recording shows nothing
        self.assertTrue(traffic.gone[0])
        self.assertTrue(np.isnan(x[-1]))
        self.assertLessEqual(np.nanmax(x), 1e-6)

    def test_an_ego_beside_or_behind_is_not_braked_for(self):
        d = clips([straight(6., 10.)])
        behind = play(d, states(2.+10*T[NOW:], 10.))  # touches the vehicle from behind
        self.assertFalse(behind.reacted.any())

    def test_clips_do_not_influence_each_other(self):
        a, b = [straight(-18, 10.), straight(-36, 10., ident=2)], [straight(-25, 9., ident=1), straight(30, 2., ident=7)]
        both = play(clips(a, b), np.concatenate([stopped(), states(5., 0.)]))
        one, two = play(clips(a), stopped()), play(clips(b), states(5., 0.))
        for ident in (1, 2):
            np.testing.assert_array_equal(track(both, ident), track(one, ident))
        for ident in (1, 7):
            np.testing.assert_array_equal(track(both, ident, 1), track(two, ident))

    def test_rows_keep_the_layout_of_the_caches(self):
        d = clips([straight(-20, 10., until=2.), straight(-34, 10., ident=2), straight(9, 10., ident=3)], [straight(8, 3., ident=5)])
        traffic = play(d, np.concatenate([stopped(), stopped()]))
        boxes, offsets = traffic.rows()
        self.assertEqual((len(offsets), offsets[-1]), (2*FRAMES+1, len(boxes)))
        for a, b in zip(offsets[:-1], offsets[1:]):
            self.assertEqual(len(set(boxes[a:b, 0])), b-a)
        np.testing.assert_array_equal(offsets[:NOW+2], d["offsets"][:NOW+2])  # history and t = 0 are as recorded
        np.testing.assert_array_equal(boxes[:offsets[NOW+1]], d["boxes"][:offsets[NOW+1]])
        k = 1*FRAMES
        np.testing.assert_array_equal(boxes[offsets[k]:], d["boxes"][d["offsets"][k]:])


@unittest.skipUnless(importlib.util.find_spec("shapely"), "shapely is needed only for the independent check")
class Recheck(unittest.TestCase):
    def test_the_separately_written_version_moves_every_vehicle_alike(self):
        from v7 import recheck
        rng = np.random.default_rng(5)
        cars = [straight(-16, 9.), straight(-30, 11., ident=2, until=3.), straight(-35, 10., yaw=np.pi/2, y=-1., ident=3),
                straight(20., 6., ident=4), straight(-60, 14., y=2.2, ident=5), straight(12., 0., y=4., ident=6, since=1.)]
        for car in cars:
            car[:, 1:3] += rng.normal(0, .03, (FRAMES, 2))
        d = clips(cars)
        ego = states(3*np.minimum(T[NOW:], 2.), np.where(T[NOW:] < 2., 3., 0.))
        for mode, driver in dict(reacting=Driver(), careless=Driver(headway=1., hardest=4.), slow=Driver(reaction=10), recorded=None).items():
            traffic = play(d, ego, driver)
            _, reacted, boxes = recheck.clip(d, 0, ego[0], recheck.MODES[mode])
            self.assertEqual(reacted, 0 if driver is None else int(traffic.reacted.sum()))
            for ident in range(1, 7):
                here = track(traffic, ident)
                self.assertEqual([j for j in range(STEPS) if np.isfinite(here[j, 0])], [j for j in range(STEPS) if (ident, j) in boxes])
                for j in range(STEPS):
                    if (ident, j) in boxes:
                        self.assertLess(np.hypot(*(here[j, :2]-boxes[ident, j][:2])), .1)


class Loop(unittest.TestCase):
    """The locked replay loop with reacting vehicles."""

    class Slower:
        """Plans to stop, and notes the vehicles it is shown."""

        def __init__(self):
            self.seen = []

        def plan(self, context):
            assert (np.diff(context.offsets).reshape(-1, FRAMES)[:, context.current+1:] == 0).all()
            self.seen.append(context.boxes.copy())
            v = context.state[:, 3]
            s = np.stack([v*t-min(3*t*t/2, 1e9) for t in (.5, 1., 1.5, 2., 2.5, 3.)], 1)
            return np.stack([np.maximum.accumulate(np.maximum(s, 0), 1), np.zeros_like(s)], 2)

    def replay(self, d, driver, executor):
        traffic, planner = Traffic(d, driver), self.Slower()
        both = Reacting(planner, executor, traffic)
        return run_v2(both, both, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]), traffic, planner

    def test_without_a_driver_the_loop_is_the_locked_one(self):
        d = clips([straight(-18, 10.), straight(30, 6., ident=2)], [straight(-12, 10.)])
        drivable = mpc.Drivable([np.array([[-200, -50], [300, -50], [300, 50], [-200, 50.]])])
        for make in (Pursuit, lambda: mpc.MPC(drivable, Seen(d["boxes"], d["offsets"], d["times"]), 100., 10., 0.)):
            trace, traffic, _ = self.replay(d, None, make())
            planner, executor = self.Slower(), make()
            want = run_v2(planner, executor, d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
            np.testing.assert_array_equal(trace, want)
            self.assertIs(traffic.rows()[0], d["boxes"])

    def test_the_planner_sees_the_vehicle_where_it_is_now(self):
        d = clips([straight(-14, 10.)])
        trace, traffic, planner = self.replay(d, Driver(), Pursuit())
        self.assertTrue(traffic.reacted[0])
        self.assertEqual(len(planner.seen), TICKS//5)
        now = planner.seen[-1][-1]  # frame 4 + 55
        self.assertLess(now[1], -14+10*5.5-1)
        np.testing.assert_array_equal(now[1:], track(traffic, 1)[55])
        boxes, offsets = traffic.rows()
        k = np.repeat(np.arange(FRAMES), np.diff(offsets)) >= NOW
        pose = trace[0, np.repeat(np.arange(FRAMES), np.diff(offsets))[k]-NOW, :3]
        self.assertFalse(intersects(pose, boxes[k, 1:]).any())
        k = np.repeat(np.arange(FRAMES), np.diff(d["offsets"])) >= NOW
        self.assertTrue(intersects(trace[0, :, :3], d["boxes"][k, 1:]).any())


if __name__ == "__main__":
    unittest.main()
