"""The independent Round 9 recomputation on made-up drives whose answers are known by hand. Needs shapely and
pyproj, which the locked environment does not have; there these tests are skipped."""
import importlib.util
import unittest

import numpy as np

READY = all(importlib.util.find_spec(m) for m in ("shapely", "pyproj"))
if READY:
    import shapely
    from round9 import recheck as rc


def straight(speed, logged, others=(), n=1):
    """n equal clips along x: the ego at one speed, the log at another, and parked 4 m x 2 m vehicles."""
    times = np.tile(np.r_[-2., -1.5, -1., -.5, np.arange(61)*.1], (n, 1))
    poses = np.zeros((n, 65, 3))
    poses[:, :, 0] = logged*times
    boxes = [[i + 1., x, y, 0., 4., 2.] for i, (x, y) in enumerate(others)]*65*n
    log = dict(poses=poses, times=times, offsets=np.arange(65*n + 1)*len(others), on_map=np.ones(n, bool),
               boxes=np.array(boxes).reshape(-1, 6))
    trace = np.zeros((n, 61, 6))
    trace[:, :, 0], trace[:, :, 3] = speed*np.arange(61)*.1, speed
    return trace, log


def road(end):
    return shapely.STRtree([shapely.box(-100, -3, end, 3)])


@unittest.skipUnless(READY, "needs shapely and pyproj")
class Metrics(unittest.TestCase):
    def test_straight_drive(self):
        trace, log = straight(5., 4.)
        m = rc.measure(trace, log, rc.vehicles(log), road(100))
        self.assertAlmostEqual(m["mean_error"][0], np.mean(np.arange(1, 61)*.1))
        self.assertAlmostEqual(m["final_error"][0], 6)
        self.assertAlmostEqual(m["progress"][0], 24)  # the log ends at 24 m, behind the ego's 30 m
        self.assertAlmostEqual(m["distance"][0], 30)
        self.assertEqual([bool(m[k][0]) for k in ("overlap", "off_map", "reaches_2m", "contact_ahead")],
                         [False, False, True, False])
        self.assertTrue(rc.measure(trace, log, rc.vehicles(log), road(29.9))["off_map"][0])

    def test_contact_and_its_side(self):
        # the ego's front is 3.9 m ahead of the rear axle, a parked vehicle's rear 2 m behind its centre
        for others, overlap, ahead in ((((35.8, 0.),), True, True), (((36., 0.),), False, False),
                                       (((35.8, 2.1),), False, False), (((1., 0.),), True, False),
                                       (((1., 1.9), (3., -1.9)), True, True)):
            trace, log = straight(5., 5., others)
            m = rc.measure(trace, log, rc.vehicles(log), road(100))
            self.assertEqual((bool(m["overlap"][0]), bool(m["contact_ahead"][0]), bool(m["contact_other"][0])),
                             (overlap, ahead, overlap and not ahead), others)

    def test_log_times(self):
        trace, log = straight(5., 5.)
        np.testing.assert_allclose(rc.at(trace, np.array([[0., .05, 3.17, 6., 6.04]]))[0, :, 0], [0, .25, 15.85, 30, 30.2])

    def test_vehicle_model(self):
        trace, log = straight(5., 5.)
        self.assertLess(max(rc.motion(trace, log).values()), 1e-9)
        trace[0, 30:, 0] += .01
        self.assertAlmostEqual(rc.motion(trace, log)["position"], .01)

    def test_cohorts(self):
        for logged, names in ((0., {"hold"}), (.05, {"hold"}), (.2, set()), (.6, {"moving"})):
            g = rc.cohorts(straight(0., logged)[1])
            self.assertEqual({k for k, v in g.items() if v[0]} - {"all", "on_map"}, names, logged)
        _, log = straight(0., 0.)
        log["poses"][0, 5:, 0] = 3
        self.assertTrue(rc.cohorts(log)["near"][0])
        log["poses"][0, 3, 0] = -.1  # 0.2 m/s
        self.assertEqual([rc.cohorts(log)[k][0] for k in ("near", "rolling")], [False, True])


@unittest.skipUnless(READY, "needs shapely and pyproj")
class Rules(unittest.TestCase):
    def test_interval_resamples_whole_drives(self):
        rng = np.random.default_rng(1)
        drive = np.repeat(["c", "a", "b"], (5, 2, 9))
        x = rng.normal(size=16)
        got = rc.interval(x, drive, seed=4, draws=400)
        picks = np.random.default_rng(4).integers(3, size=(400, 3))
        means = [np.concatenate([x[drive == "abc"[i]] for i in row]).mean() for row in picks]
        np.testing.assert_allclose([got["estimate"], got["low"], got["high"]], [x.mean(), *np.percentile(means, [2.5, 97.5])])
        self.assertEqual((got["clips"], got["drives"], got["lower"] + got["higher"]), (16, 3, 3))

    def test_verdicts(self):
        good = dict(estimate=-.01, low=-.02, high=-.005, drives=9)

        def ask(**changed):
            return rc.verdicts(lambda c, cohort, metric: dict(good, **changed.get(f"{c}_{metric}_{cohort}", {})))[0]
        self.assertEqual(ask(), dict(C1="confirmed", C2="confirmed", C3="descriptive"))
        self.assertEqual(ask(C1_overlap_all=dict(high=0.)), dict(C1="not confirmed", C2="descriptive", C3="descriptive"))
        self.assertEqual(ask(C1_reaches_2m_near=dict(estimate=-.021))["C1"], "rejected")
        self.assertEqual(ask(C1_mean_error_all=dict(estimate=.05))["C1"], "confirmed")
        self.assertEqual(ask(C2_mean_error_all=dict(high=.001))["C2"], "not confirmed")
        self.assertEqual(ask(C2_reaches_2m_hold=dict(high=.0151))["C2"], "rejected")
        self.assertEqual(ask(C2_contact_ahead_all=dict(drives=1))["C2"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
