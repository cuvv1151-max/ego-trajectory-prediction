import unittest
import numpy as np
import torch
from experiments.history59 import mix_weight, revision, check_field, option
from experiments.history59_fit import Router, forecast
from experiments.history59_report import routing, load_run
from experiments.history59_audit import (FIELDS, compare, per_clip, table_changes, verdict)


def state(speeds):
    s = torch.tensor(speeds, dtype=torch.float32)[:, None]
    return torch.cat([s, torch.zeros(len(s), 13)], 1)


class RoutingWeightTests(unittest.TestCase):
    def test_fixed_rules(self):
        x = state([0., .05, .0999, .1, .3])
        np.testing.assert_array_equal(mix_weight("hard", x, None)[:, 0], 0)
        np.testing.assert_array_equal(mix_weight("weighted", x, None)[:, 0], 1)
        np.testing.assert_array_equal(mix_weight("switch", x, None)[:, 0], [0, 0, 0, 1, 1])

    def test_smooth_ramp_is_centred_on_the_switch(self):
        w = mix_weight("smooth", state([0., .05, .1, .15, .3]), None)[:, 0]
        torch.testing.assert_close(w, torch.tensor([0., 0., .5, 1., 1.]))
        dense = mix_weight("smooth", state(np.linspace(0, .2, 101)), None)[:, 0]
        self.assertTrue((dense.diff() >= 0).all())

    def test_smooth_slope_amplifies_speed_differences(self):
        s = torch.tensor([[.1]], requires_grad=True)
        mix_weight("smooth", torch.cat([s, torch.zeros(1, 13)], 1), None).sum().backward()
        self.assertAlmostEqual(s.grad.item(), 15., places=3)

    def test_learned_uses_router_and_unknown_mode_fails(self):
        x = state([.0, .2])
        w = mix_weight("learned", x, lambda z: torch.full((len(z), 1), .3))
        torch.testing.assert_close(w, torch.full((2, 1), .3))
        with self.assertRaises(ValueError):
            mix_weight("blend", x, None)


class RouterTests(unittest.TestCase):
    def test_router_output_and_clamp(self):
        torch.manual_seed(0)
        gate = Router().eval()
        x = torch.zeros(3, 14)
        x[1, 0], x[2, 0] = 100., 1000.
        with torch.no_grad():
            w = gate(x)
        self.assertEqual(w.shape, (3, 1))
        self.assertTrue(((w > 0) & (w < 1)).all())
        torch.testing.assert_close(w[1], w[2])

    def test_forecast_scales_by_start_probability(self):
        path = torch.ones(2, 6)
        net = lambda x: (path, torch.tensor([0., 2.]), None)
        expected = path*torch.tensor([.5, 1/(1+np.exp(-2.))], dtype=torch.float32)[:, None]
        torch.testing.assert_close(forecast(net, torch.zeros(2, 14)), expected)


class RevisionTests(unittest.TestCase):
    def test_consistent_plans_have_no_revision(self):
        k = np.arange(12)[:, None]
        j = np.arange(6)[None, :]
        world = np.zeros((1, 12, 6, 2))
        world[0, :, :, 0] = .5*k+.5*(j+1)       # 1 m/s along x, replanned every 0.5 s
        np.testing.assert_allclose(revision(world), np.zeros((1, 11)), atol=1e-12)
        world[0, 3, 1, 1] += .2                 # step 3 moves its 1.0 s point sideways
        expected = np.zeros((1, 11))
        expected[0, 2] = .2
        np.testing.assert_allclose(revision(world), expected, atol=1e-12)


class VerificationToleranceTests(unittest.TestCase):
    def test_events_must_match_exactly(self):
        a = np.array([0., 1., 0.])
        self.assertEqual(check_field("reaches_2m", a, a.copy()), 0.)
        with self.assertRaises(AssertionError):
            check_field("off_map", a, np.array([0., 1., 1.]))

    def test_trajectory_tolerances(self):
        a = np.zeros(1683)
        b = a.copy()
        b[100] = .9e-5
        self.assertAlmostEqual(check_field("mean_error", a, b), .9e-5)
        b[100] = 1.5e-5                       # the seed 37 smooth discrepancy
        with self.assertRaises(AssertionError):
            check_field("mean_error", a, b)
        self.assertAlmostEqual(check_field("final_error", a, b), 1.5e-5)
        b[100] = 6e-5
        with self.assertRaises(AssertionError):
            check_field("final_error", a, b)

    def test_non_finite_values_are_rejected(self):
        with self.assertRaises(ValueError):
            check_field("mean_error", np.zeros(2), np.array([0., np.nan]))

    def test_command_line_options(self):
        argv = ["x", "map.gpkg", "37", "--only=smooth", "--tag=repeat", "--only=switch"]
        self.assertEqual(option(argv, "only"), "switch")
        self.assertEqual(option(argv, "tag"), "repeat")
        self.assertIsNone(option(argv[:3], "tag"))


class ReportTests(unittest.TestCase):
    def test_routing_summary(self):
        active = np.zeros((3, 12), bool)
        active[0, 2:6] = True
        active[2, :2] = True
        weight = np.full((2, 12), .1)
        weight[0, :7] = [0, 0, .2, .7, .7, .3, .9]   # step 6 is inactive: no flip counted
        weight[1, :2] = .6
        rev = np.vstack([np.arange(11)*.01, np.full(11, .05)])
        z = dict(active=active, ever=active.any(1), weight=weight, revision=rev)
        got = routing(z, np.ones(3, bool))
        expected = [2, .4, 3.1/6, 1., .05, np.quantile(rev, .95), .075]
        np.testing.assert_allclose(got, expected)
        self.assertIsNone(routing(z, np.array([False, True, False])))

    def test_override_skips_disk(self):
        sentinel = dict(seed=np.array(37))
        self.assertIs(load_run("smooth", 37, {("smooth", 37): sentinel}), sentinel)


def replay(n=5, ever=(0, 2, 3)):
    mask = np.zeros(n, bool)
    mask[list(ever)] = True
    m = mask.sum()
    z = {k: np.linspace(1, 2, n) for k in ("mean_error", "final_error")}
    z.update({k: np.zeros(n) for k in ("off_map", "overlap", "reaches_2m")})
    z.update(first=np.zeros((n, 6, 2)), active=np.zeros((n, 12), bool),
             revision=np.zeros((m, 11)), weight=np.zeros((m, 12)))
    z["active"][mask, 3] = True
    return z, mask


class AuditTests(unittest.TestCase):
    def test_compare_locates_every_field(self):
        saved, ever = replay()
        other = {k: v.copy() for k, v in saved.items()}
        other["mean_error"][2] += 1.5e-5
        other["reaches_2m"][0] = 1.
        other["weight"][1, 5] = .25           # second ever clip is clip 2
        other["first"][3, 4, 1] -= 2e-5
        rows = {r["field"]: r for r in compare(saved, other, ever)}
        self.assertEqual(set(rows), set(FIELDS))
        self.assertEqual(rows["mean_error"]["clips"], [2])
        self.assertAlmostEqual(rows["mean_error"]["max_abs"], 1.5e-5)
        self.assertEqual((rows["reaches_2m"]["kind"], rows["reaches_2m"]["clips"]), ("event", [0]))
        self.assertEqual(rows["weight"]["clips"], [2])
        self.assertEqual(rows["first"]["clips"], [3])
        self.assertEqual(rows["off_map"]["differing"], 0)

    def test_compare_rejects_shape_changes(self):
        saved, ever = replay()
        other = dict(saved, revision=np.zeros((2, 11)))
        with self.assertRaises(ValueError):
            compare(saved, other, ever)

    def test_per_clip_reduces_trailing_axes(self):
        a = np.zeros((2, 6, 2))
        b = a.copy()
        b[1, 3, 0] = -.5
        np.testing.assert_array_equal(per_clip(a, b), [0, .5])

    def test_table_changes_respect_reporting_precision(self):
        keys = ("subset", "mode")
        base = [dict(subset="all", mode="smooth", value="0.1234500", n="1683", new=""),
                dict(subset="hold", mode="smooth", value="0.0168", n="357", new="0")]
        same = [dict(base[0], value="0.1234502"), dict(base[1])]
        self.assertEqual(table_changes(base, same, keys), [])
        boundary = [dict(base[0], value="0.1234549"), dict(base[1])]
        self.assertEqual(table_changes([dict(base[0], value="0.1234551"), base[1]], boundary, keys), [])
        moved = [dict(base[0], value="0.12347"), dict(base[1], new="1")]
        changes = table_changes(base, moved, keys)
        self.assertEqual([(c[0], c[1]) for c in changes],
                         [(("all", "smooth"), "value"), (("hold", "smooth"), "new")])
        with self.assertRaises(ValueError):
            table_changes(base, same[:1], keys)

    def test_verdict_order(self):
        quiet = [dict(kind="event", differing=0), dict(kind="continuous", differing=1)]
        flip = [dict(kind="event", differing=1)]
        self.assertEqual(verdict(quiet, []), "accept")
        self.assertEqual(verdict(quiet, [("pairs",)]), "update")
        self.assertEqual(verdict(flip, []), "events")
        self.assertEqual(verdict(quiet, [], repeat_rows=flip), "nondet")


if __name__ == "__main__":
    unittest.main()
