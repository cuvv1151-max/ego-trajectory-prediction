import unittest

import numpy as np

from experiments.round8_pilot import Pilot
from src.models import mpc, mpc_hold
from src.simulation.executor import run_with
from tests.test_round7_mpc import Straight, road, scene

CONFIG = mpc.GRID[2]


def accelerating(n=2, gap=8., a=2., start=1.):
    """Ego at rest behind a vehicle that starts moving at t = start with acceleration a."""
    times = np.r_[np.arange(-4, 1)*.5, np.arange(1, 61)*.1]
    poses = np.zeros((n, 65, 3))
    boxes, offsets = [], [0]
    for i in range(n):
        for t in times:
            dt = max(0., t-start)
            boxes.append([1, gap + .5*a*dt*dt, 0., 0., 4.5, 1.9])
            offsets.append(len(boxes))
    return dict(poses=poses, times=np.tile(times, (n, 1)), boxes=np.array(boxes), offsets=np.array(offsets))


class HoldTests(unittest.TestCase):
    def run_pair(self, d, policy, a, b):
        args = d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"]
        return run_with(policy, a, *args), run_with(policy, b, *args)

    def test_h0_is_the_pilot_hold_variant(self):
        for d, speed in ((scene(speed=10., gap=40.), 10.), (scene(n=2, speed=0., gap=-6.5, car_speed=4.), 0.)):
            t = lambda: mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"])
            a, b = self.run_pair(d, Straight(speed), Pilot(road(), t(), 100., 10., 0., hold=True),
                                 mpc_hold.make("H0", road(), t(), CONFIG))
            np.testing.assert_array_equal(a, b)

    def test_constant_acceleration_matches_constant_velocity_for_steady_traffic(self):
        d = scene(speed=10., gap=40., car_speed=6.)
        t = lambda: mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"])
        a, b = self.run_pair(d, Straight(10.), mpc_hold.make("H0", road(), t(), CONFIG), mpc_hold.make("H1", road(), t(), CONFIG))
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_motion_estimates_speed_and_acceleration(self):
        d = accelerating(start=-3.)
        ep, box, vel, s_now, acc, direction = mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]).motion(20)
        self.assertAlmostEqual(acc[0], 2., places=6)
        self.assertAlmostEqual(s_now[0], 2.*(2.+3.), places=6)
        np.testing.assert_allclose(direction[0], [1., 0.])
        np.testing.assert_allclose(mpc_hold.travel(np.array([4.]), np.array([-2.]), np.array([1., 3.])), [[3., 4.]])

    def test_ca_sees_that_a_starting_vehicle_pulls_away_where_cv_predicts_contact(self):
        # The lead started 1 s ago at 2.5 m/s^2; the ego accelerates at 2 m/s^2 from rest 7 m behind it.
        d = accelerating(n=1, gap=7., a=2.5, start=-1.)
        state = np.zeros((1, 6))
        roll = mpc.rollout(state, np.full((1, 1, 2), [2., 0.]))
        hits = {}
        for name in ("H0", "H1"):
            h = mpc_hold.make(name, road(), mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
            hits[name] = h.contacts(state, roll, 0, h.traffic.motion(0)).any()
        self.assertEqual(hits, {"H0": True, "H1": False})

    def test_h2_drops_faster_vehicles_ahead_from_the_contact_cost(self):
        d = scene(speed=5., gap=12., car_speed=9.)
        h = mpc_hold.make("H2", road(), mpc_hold.Traffic(d["boxes"], d["offsets"], d["times"]), CONFIG)
        state = np.column_stack([d["poses"][:, 4], np.full(3, 5.), np.zeros((3, 2))])
        rows = h.traffic.motion(0)
        roll = mpc.rollout(state, np.zeros((3, 1, 2)))
        self.assertFalse(h.contacts(state, roll, 0, rows).any())
        slow = scene(speed=5., gap=12., car_speed=1.)
        h2 = mpc_hold.make("H2", road(), mpc_hold.Traffic(slow["boxes"], slow["offsets"], slow["times"]), CONFIG)
        roll = mpc.rollout(state, np.full((3, 1, 2), [2.5, 0.]))
        self.assertTrue(h2.contacts(state, roll, 0, h2.traffic.motion(0)).any())

    def test_hold_rule_blocks_positive_offsets_only_while_the_plan_stops(self):
        h = mpc_hold.make("H0", road(), None, CONFIG)
        state = np.zeros((2, 6))
        plan = np.zeros((2, 6, 2))
        plan[1, :, 0] = np.arange(1, 7)
        roll = mpc.rollout(state, np.zeros((2, len(h.offsets), 2)))
        cost = h.costs(state, plan, 0, roll)
        positive = h.offsets[:, 0] > 0
        self.assertTrue(np.isinf(cost[0, positive]).all() and np.isfinite(cost[0, ~positive]).all())
        self.assertTrue(np.isfinite(cost[1]).all())


if __name__ == "__main__":
    unittest.main()


class SelectTests(unittest.TestCase):
    def test_lowest_overlap_among_candidates_passing_in_both_cities(self):
        import csv
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from experiments import round8_mpc as r8
        head = ["candidate", "seeds", "cohort", "metric", "clips", "drives", "R0", "candidate_value", "difference", "low",
                "high", "drives_lower", "drives_tied", "drives_higher"]

        def write(path, values):
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(head)
                for name, (rate, near) in values.items():
                    w.writerow([name, "all_seeds", "all", "overlap", 1, 1, .05, rate, rate-.05, 0, rate-.04, 0, 0, 0])
                    w.writerow([name, "all_seeds", "hold", "reaches_2m", 1, 1, 0, 0, 0, 0, .005, 0, 0, 0])
                    w.writerow([name, "all_seeds", "all", "off_map", 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
                    w.writerow([name, "all_seeds", "all", "mean_error", 1, 1, 0, 0, .02, 0, 0, 0, 0, 0])
                    w.writerow([name, "all_seeds", "near", "reaches_2m", 1, 1, 0, 0, near, 0, 0, 0, 0, 0])

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write(tmp/"round8_mpc_boston.csv", {"H0": (.02, -.04), "H1": (.025, -.01), "H2": (.03, -.015)})
            write(tmp/"round8_mpc_singapore.csv", {"H0": (.01, -.03), "H1": (.012, 0.), "H2": (.011, -.01)})
            with patch.object(r8, "RESULTS", tmp), patch.object(r8, "SELECTION", tmp/"sel.json"), patch("builtins.print"):
                r8.select()
                record = json.loads((tmp/"sel.json").read_text())
        self.assertEqual(record["qualifying"], ["H1", "H2"])
        self.assertEqual(record["chosen"], "H1")
        self.assertEqual((record["comparisons"], record["systems"]), (["C1", "C3"], ["R0", "R1", "S"]))
