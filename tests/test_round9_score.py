"""Data-free tests of the round 9 scoring harness. No map, log, weight or test cache is needed."""
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from round9 import score
from src.datasets.scene_context import Lights, MapIndex
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import V1Policy, run_v2
from tests.test_scene_context import LINES
from tests.test_v2_dev_replay import GROUPS, SQUARE
from tests.test_v2_samples import logged

FRAMES = score.FRAMES


def clips(n=6, seed=3, parents=("a", "a", "b", "b", "b", "c")):
    d, _ = logged(n=n, seed=seed)
    d.update(T=np.array([f"t{i}" for i in range(n)]), S=np.array([f"s{i}" for i in range(n)]),
             parent=np.array(parents[:n]), on_map=np.ones(n, bool))
    return d


def signals(folder, d):
    """A light on connector 7 for every second clip, in the ingest's layout."""
    episode = np.arange(0, len(d["T"]), 2)
    np.savez(folder/"signals.npz", T=d["T"], times=d["times"][:, [0, 1, 2, 3, 4, *range(9, 60, 5)]], episode=episode,
             frame=np.full(len(episode), 4), connector=np.full(len(episode), 7), status=np.full(len(episode), "red"))
    return folder/"signals.npz"


class Straight:
    """A v1 policy that keeps one speed per seed."""

    def __init__(self, speed):
        self.speed = speed

    def plan(self, mode, pose, raw, actors):
        reach = self.speed*np.arange(1, 7)*.5
        return np.tile(np.column_stack([reach, np.zeros(6)]), (len(pose), 1, 1))


class ToySystem(score.System):
    """Runs the real replay with a stand-in for the trained planners."""

    def __init__(self, name, seed, city):
        self.name, self.seed, self.city = name, seed, city

    def planner(self, d, lights, routes):
        if self.name == "P":
            planner = V1Policy(Straight(6.))
            planner.fallbacks = dict(no_lane=1, all_zero=2, emergency=0)
            return planner
        counted = score.Counted(V1Policy(Straight({"R0": 3., "R1": 3., "G": 4.}[self.name] + self.seed/100)))
        return SimpleNamespace(plan=counted.plan, v1=counted) if self.name == "G" else counted

    def executor(self, d):
        return Pursuit()


class Binding(unittest.TestCase):
    def test_bound_functions_leave_their_module_alone(self):
        from experiments import history55
        before = history55.Dynamic.__init__.__globals__["read_map"]
        fake = score.bound(history55.Dynamic.__init__, read_map=lambda path: "layers")
        self.assertEqual(fake.__globals__["read_map"](None), "layers")
        self.assertIs(history55.Dynamic.__init__.__globals__["read_map"], before)

    def test_the_locked_reader_does_not_know_las_vegas(self):
        """Why the adapter is needed: the zone lookup fails for EPSG 32611 and the adapter's does not."""
        db = SimpleNamespace(execute=lambda q: [("projectedCoordSystem", "epsg:32611"), ("geographicCoordSystem", "epsg:4326")])
        with self.assertRaises(KeyError):
            score.hdmap.map_zone(db)
        self.assertEqual(score.vegas.vegas_zone(db), 11)


class Drives(unittest.TestCase):
    def test_per_drive_layout_round_trip(self):
        d = clips()
        routes = [(10,), (), (30, -70), (10, 30), (-70,), (10,)]
        index = MapIndex.build(LINES, GROUPS)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path = signals(tmp, d)
            whole = Lights.load(path, d)
            (tmp/"drives").mkdir()
            records = score.as_drives(d, path, routes, tmp/"drives")
            self.assertEqual([(r["parent"], r["clips"]) for r in records], [("a", 2), ("b", 3), ("c", 1)])
            city = SimpleNamespace(index=index)
            for record in records:
                one, lights, one_routes = score.load_drive(tmp/"drives"/record["parent"], record)
                rows = np.flatnonzero(d["parent"] == record["parent"])
                np.testing.assert_array_equal(one["poses"], d["poses"][rows])
                self.assertEqual(one_routes, [routes[r] for r in rows])
                self.assertEqual([lights.at(j, 4, 7) for j in range(len(rows))], [whole.at(int(r), 4, 7) for r in rows])
                self.assertTrue(score.same_tokens(city, d, whole, routes, one, lights, one_routes))
                if len(rows) > 1:
                    self.assertFalse(score.same_tokens(city, d, whole, routes, one, lights, one_routes[::-1]))
            whole_trace = run_v2(V1Policy(Straight(4.)), Pursuit(), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
            parts = []
            for record in records:
                one, _, _ = score.load_drive(tmp/"drives"/record["parent"], record, False)
                parts.append(run_v2(V1Policy(Straight(4.)), Pursuit(), one["poses"][:, :5], one["times"][:, :5],
                                    one["boxes"], one["offsets"]))
            np.testing.assert_array_equal(np.concatenate(parts), whole_trace)

    def test_changed_cache_or_foreign_clip_is_refused(self):
        d = clips()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"drives").mkdir()
            records = score.as_drives(d, signals(tmp, d), [()]*6, tmp/"drives")
            with self.assertRaisesRegex(ValueError, "Unexpected clips"):
                score.load_drive(tmp/"drives"/"a", dict(records[0], clips=5))
            np.savez(tmp/"drives"/"a"/"routes.npz", T=d["T"][:2], roadblocks=np.zeros(0, int), offsets=np.zeros(3, int))
            with self.assertRaisesRegex(ValueError, "Cache drift"):
                score.load_drive(tmp/"drives"/"a", records[0])


def rows_for(comparison, change=None, drives=100, missing=None, thin=None):
    """Pooled rows in the layout of round65_calibrate.table that pass every rule, with one value changed.
    The cohort thin has a single drive."""
    values = {}
    for cohort, metric, stat, sign, limit in (score.PRIMARY[comparison], *score.GUARDS[comparison]):
        values.setdefault((cohort, metric), dict(difference=-.01 if sign != ">=" else 0., low=-.02, high=-.001))
    if change:
        cohort, metric, stat, value = change
        values[cohort, metric][stat] = value
    return [["all seeds", c, m, 1000, 1 if c == thin else drives, .1, .1, v["difference"], v["low"], v["high"], 1, 1, 1]
            for (c, m), v in values.items() if (c, m) != missing]


class Rules(unittest.TestCase):
    def verdicts(self, c1=None, c2=None):
        return score.decide(dict(C1=c1 or rows_for("C1"), C2=c2 or rows_for("C2"), C3=[]))

    def test_registered_limits(self):
        criteria, verdicts = self.verdicts()
        self.assertEqual(verdicts, dict(C1="confirmed", C2="confirmed", C3="descriptive"))
        self.assertTrue(all(c[-1] for c in criteria if c[1] != "verdict"))
        self.assertEqual([c[1:6] for c in criteria if c[0] == "C1"][:5],
                         [["primary", "all", "overlap", "high", "< 0"], ["G1", "hold", "reaches_2m", "high", "<= 0.015"],
                          ["G2", "all", "off_map", "difference", "<= 0.005"], ["G3", "all", "mean_error", "difference", "<= 0.05"],
                          ["G4", "near", "reaches_2m", "difference", ">= -0.02"]])
        self.assertEqual([c[1:6] for c in criteria if c[0] == "C2"][:5],
                         [["primary", "all", "mean_error", "high", "< 0"], ["G1", "all", "overlap", "difference", "<= 0.005"],
                          ["G2", "all", "off_map", "difference", "<= 0.005"], ["G3", "hold", "reaches_2m", "high", "<= 0.015"],
                          ["G4", "all", "contact_ahead", "difference", "<= 0.005"]])

    def test_each_guard_alone_rejects_and_is_the_only_one_marked(self):
        """The order handed to the registered verdict matches the labels in the record."""
        for name in ("C1", "C2"):
            for n, (cohort, metric, stat, sign, limit) in enumerate(score.GUARDS[name], 1):
                bad = limit + (-.001 if sign == ">=" else .001)
                changed = rows_for(name, (cohort, metric, stat, bad))
                criteria, verdicts = self.verdicts(**{name.lower(): changed})
                self.assertEqual(verdicts[name], "rejected", (name, cohort, metric))
                failed = [c[1] for c in criteria if c[0] == name and c[1] != "verdict" and not c[-1]]
                self.assertEqual(failed, [f"G{n}"])
                edge = rows_for(name, (cohort, metric, stat, limit))
                self.assertEqual(self.verdicts(**{name.lower(): edge})[1][name], "confirmed")

    def test_primary_and_gating(self):
        flat = rows_for("C1", ("all", "overlap", "high", 0.))
        criteria, verdicts = self.verdicts(c1=flat)
        self.assertEqual((verdicts["C1"], verdicts["C2"]), ("not confirmed", "descriptive"))
        self.assertEqual([c[1] for c in criteria if c[0] == "C1" and c[-1] is False], ["primary"])
        self.assertTrue([c for c in criteria if c[0] == "C2" and c[1] == "primary"], "C2 estimates are always published")
        self.assertEqual(self.verdicts(c2=rows_for("C2", ("all", "mean_error", "high", .01)))[1]["C2"], "not confirmed")

    def test_thin_or_missing_cohorts_are_inconclusive(self):
        self.assertEqual(self.verdicts(c1=rows_for("C1", drives=1))[1]["C1"], "inconclusive")
        self.assertEqual(self.verdicts(c1=rows_for("C1", thin="near"))[1]["C1"], "inconclusive")
        self.assertEqual(self.verdicts(c2=rows_for("C2", thin="hold"))[1]["C2"], "inconclusive")
        self.assertEqual(self.verdicts(c1=rows_for("C1", missing=("near", "reaches_2m")))[1]["C1"], "inconclusive")
        self.assertEqual(self.verdicts(c2=rows_for("C2", ("all", "contact_ahead", "difference", float("nan"))))[1]["C2"],
                         "inconclusive")


class Agreement(unittest.TestCase):
    def test_share_and_means(self):
        old = {k: np.zeros(200) for k in score.METRICS}
        old["T"] = np.arange(200)
        self.assertTrue(score.agreement(old, old)["passed"])
        one = dict(old, mean_error=np.r_[.01, np.zeros(199)])
        self.assertTrue(score.agreement(one, old)["passed"])
        three = dict(old, mean_error=np.r_[np.full(3, .01), np.zeros(197)])
        self.assertFalse(score.agreement(three, old)["passed"])
        self.assertFalse(score.agreement(dict(old, overlap=np.r_[1., np.zeros(199)]), old)["passed"])
        with self.assertRaises(AssertionError):
            score.agreement(dict(old, T=np.arange(200) + 1), old)


class Gate(unittest.TestCase):
    def test_lock_drift_stops_and_names_the_field(self):
        with patch.object(score.lock, "run", side_effect=ValueError("Missing lock or drift")), \
                patch.object(score, "read", return_value=dict(runtime=dict(os="A", packages=dict(numpy="1")))), \
                patch.object(score.lock, "build", return_value=dict(runtime=dict(os="B", packages=dict(numpy="1")))):
            with self.assertRaises(SystemExit) as stop:
                score.gate("map")
        self.assertIn("runtime.os: locked 'A', now 'B'", str(stop.exception))
        self.assertNotIn("numpy", str(stop.exception))

    def test_other_lock_failures_keep_their_message(self):
        with patch.object(score.lock, "run", side_effect=ValueError("Map drift")), \
                patch.object(score.lock, "build", side_effect=AssertionError("must not be rebuilt")):
            with self.assertRaisesRegex(SystemExit, "Map drift"):
                score.gate("map")

    def test_verify_records_every_check_and_fails_on_one(self):
        good = dict(clips=9, exact=1., close=1., largest_gap=0., mean_differences={}, passed=True)
        for bad in (None, "whole", "by_drive", "drives_vegas"):
            asked = []

            def fake(kind):
                def run(*args):
                    asked.append((kind, args))
                    fails = kind == bad and (kind == "drives_vegas" or args[-1] == "G")
                    return dict(good, passed=not fails) if kind != "drives_vegas" else dict(clips={}, passed=not fails)
                return run
            inline = lambda jobs, tasks: ((n, t[0](*t[1:])) for n, t in enumerate(tasks))
            with tempfile.TemporaryDirectory() as tmp, patch.object(score, "ROOT", Path(tmp)), patch.object(score, "pooled", inline), \
                    patch.object(score, "sha", return_value="k"), patch.object(score.lock, "run") as lock, \
                    patch.object(score.lock, "runtime", return_value={}), contextlib.redirect_stdout(io.StringIO()), \
                    patch.multiple(score, **{k: fake(k) for k in ("whole", "by_drive", "drives_vegas")}):
                (Path(tmp)/"results").mkdir()
                if bad:
                    with self.assertRaises(SystemExit):
                        score.verify("b", "s", "v")
                else:
                    score.verify("b", "s", "v")
                record = json.loads((Path(tmp)/score.CHECK).read_text())
                lock.assert_called_once_with("check", Path("v"))
                calls = len(asked)
                with patch.object(score, "read", lambda p: json.loads((Path(tmp)/p).read_bytes())):
                    for change, repeats in ((None, bad is not None), (dict(runtime=dict(os="new")), True), (dict(code="old"), True)):
                        before = len(asked)
                        (Path(tmp)/score.CHECK).write_text(json.dumps(dict(record, **change or {})))
                        with contextlib.suppress(SystemExit):
                            score.verify("b", "s", "v")
                        self.assertEqual(len(asked) > before, repeats, (bad, change))
                del asked[calls:]
            self.assertEqual((record["passed"], record["code"]), (bad is None, "k"))
            self.assertEqual([len([a for a in asked if a[0] == k]) for k in ("whole", "by_drive", "drives_vegas")], [8, 4, 1])
            self.assertEqual({a[1][:2] for a in asked if a[0] == "whole"}, {("boston", Path("b")), ("singapore", Path("s"))})

    def test_a_failed_job_stops_the_pool(self):
        self.assertEqual(dict(score.pooled(2, [(abs, -1), (abs, -2)])), {0: 1, 1: 2})
        with self.assertRaises(TypeError):
            dict(score.pooled(2, [(abs, "x")]))

    def test_a_failed_or_older_check_stops(self):
        manifest = dict(lock="k", drives=[dict(parent="a")])
        for record, allowed in ((dict(passed=True, code="k"), True), (dict(passed=False, code="k"), False),
                                (dict(passed=True, code="old"), False)):
            answers = {score.MANIFEST: manifest, score.CHECK: record, score.SPLIT: dict(assignments=dict(test=["a"]))}
            with tempfile.TemporaryDirectory() as tmp, patch.object(score.lock, "run"), patch.object(score, "published") as public, \
                    patch.object(score, "sha", return_value="k"), patch.object(score, "read", side_effect=lambda p: answers[p]), \
                    patch.object(score, "ROOT", Path(tmp)):
                (Path(tmp)/"results").mkdir()
                (Path(tmp)/score.CHECK).write_text("{}")
                if allowed:
                    self.assertEqual(score.gate("map"), manifest)
                    public.assert_called_once_with([score.MANIFEST, *score.OWN])
                else:
                    with self.assertRaises(SystemExit):
                        score.gate("map")

    def test_unpublished_code_stops(self):
        answers = {score.MANIFEST: dict(lock="k", drives=[]), score.SPLIT: dict(assignments=dict(test=[]))}
        for reason in (ValueError("Unpublished round9/score.py"), subprocess.CalledProcessError(128, ["git", "show"])):
            with patch.object(score.lock, "run"), patch.object(score, "sha", return_value="k"), \
                    patch.object(score, "read", side_effect=lambda p: answers[p]), patch.object(score, "published", side_effect=reason):
                with self.assertRaisesRegex(SystemExit, "Publish this harness on main"):
                    score.gate("map")

    def test_new_code_stays_out_of_the_locked_folders(self):
        for name in score.OWN:
            if name.endswith(".py"):
                self.assertNotIn(name.split("/")[0], ("src", "experiments", "tools"))


class EndToEnd(unittest.TestCase):
    """Three invented drives through run_job, status and report, with stand-ins for maps and planners."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        d = clips()
        d["poses"][:2, :, :2] = d["poses"][:2, 4:5, :2]  # two recorded holds
        for name in ("results", "cache"):
            (self.tmp/name).mkdir()
        records = score.as_drives(d, signals(self.tmp, d), [()]*6, self.tmp/"cache")
        (self.tmp/score.MANIFEST).write_text(json.dumps(dict(lock="k", clips=6, drives=records)))
        city = SimpleNamespace(rings=[SQUARE])
        # Per drive: the first clip touches a vehicle ahead, the second one elsewhere, the rest none.
        side = lambda trace, d: np.where(np.arange(len(trace)) == 0, 1, np.where(np.arange(len(trace)) == 1, 2, 0))
        for target, name, value in ((score, "ROOT", self.tmp), (score, "OUT", self.tmp/"out"), (score, "System", ToySystem),
                                    (score, "City", lambda *a: city), (score.ingest, "OUT", self.tmp/"cache"),
                                    (score, "stamp", lambda: "id"), (score, "contact_side", side),
                                    (score, "read", lambda p: json.loads((self.tmp/p).read_bytes()))):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.d = d

    def quiet(self, fn, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fn(*args)
        return out.getvalue()

    def test_run_resume_and_report(self):
        printed = "".join(self.quiet(score.run_job, *job, "map", "id") for job in score.RUNS)
        for word in ("error", "overlap", "off", "contact"):
            self.assertNotIn(word, printed)
        self.assertIn("3 of 3 drives", printed)
        self.assertIn("Replays complete", self.quiet(score.status))
        path = score.output("R0", 17, 0, "a")
        before = path.stat().st_mtime_ns
        self.quiet(score.run_job, "R0", 17, "map", "id")
        self.assertEqual(path.stat().st_mtime_ns, before)
        with self.assertRaisesRegex(ValueError, "another run"):
            score.run_job("R0", 17, "map", "other")
        with np.load(path) as z:
            self.assertEqual(z["trace"].shape, (2, 61, 6))
            self.assertEqual((int(z["plans"]), int(z["r0_plans"])), (24, 24))
        text = self.quiet(score.report)
        self.assertIn("Verdict C1", text)
        record = json.loads((self.tmp/"results/round9_run.json").read_text())
        self.assertEqual((record["clips"], record["drives"]), (6, 3))
        self.assertAlmostEqual(record["runs"]["P"]["all_zero"], 6/72)
        rows = [r.split(",") for r in (self.tmp/"results/round9_systems.csv").read_text().splitlines()]
        overall = {(r[0], r[2]): r for r in rows if r[1] == "all"}
        self.assertEqual(overall["P", "mean_error"][6], overall["P", "mean_error"][7], "P's one replay stands for each seed")
        self.assertNotEqual(overall["G", "mean_error"][6], overall["G", "mean_error"][7])
        self.assertEqual([float(overall["R1", k][5]) for k in ("contact_ahead", "contact_other")], [.5, .333333])
        score_rows = [r.split(",") for r in (self.tmp/"results/round9_scores.csv").read_text().splitlines()[1:]]
        c2 = next(r for r in score_rows if r[0] == "C2" and r[3:6] == ["all_seeds", "all", "mean_error"])
        self.assertAlmostEqual(float(c2[10]), float(overall["G", "mean_error"][5]) - float(overall["R1", "mean_error"][5]), 5)
        self.quiet(score.report)  # the same result again is accepted
        (self.tmp/"results/round9_decision.csv").write_text("changed")
        with self.assertRaises(SystemExit):
            self.quiet(score.report)

    def test_report_needs_every_replay(self):
        for job in score.RUNS[:-1]:
            self.quiet(score.run_job, *job, "map", "id")
        self.assertIn("Replays not complete", self.quiet(score.status))
        with self.assertRaisesRegex(ValueError, "3 replays are missing"):
            score.report()


if __name__ == "__main__":
    unittest.main()
