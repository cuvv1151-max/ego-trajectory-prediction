"""Tests of V7's drives, freeze, replays and rules on invented data. No network, map or model needed."""
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np

from round9 import score as old
from tests.test_round9_prefetch import archive
from tests.test_round9_score import SQUARE, ToySystem, clips, signals
from tools import round9_batch as batch
from tools.round9_split import SPLIT, read
from v7 import drives, freeze, loop, score


def quiet(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*args)
    return out.getvalue()


def rebuild(drive, pairs, map_path, key, out):
    """Stands in for drives.prepare: unpacks the drive from the downloaded ranges alone, in the other process."""
    if (out/drive).is_dir():
        return dict(parent=drive, sizes=[(out/drive/Path(r["path"]).name).stat().st_size for _, r in pairs])
    work = out/f"{drive}.work"
    work.mkdir()
    with contextlib.redirect_stdout(io.StringIO()):
        for part, row in pairs:
            batch.bind(batch.download, FOLDER=work, CACHE=out/"chunks")(part, row)
    work.rename(out/drive)
    return rebuild(drive, pairs, map_path, key, out)


class Drives(unittest.TestCase):
    def test_the_next_unopened_drives_in_registered_order(self):
        groups, names = read(SPLIT)["assignments"], drives.chosen()
        self.assertEqual((len(names), len(set(names))), (50, 50))
        self.assertEqual(names, groups["reserve"][:50])
        self.assertFalse(set(names) & {*groups["test"], *groups["integration"], *groups["excluded"]})

    def test_databases_are_sorted_within_a_drive(self):
        rows = [dict(path=f"x/{n}.db", packed=5) for n in ("b_9_9", "a_5_5", "b_1_1")]
        out = drives.plan([dict(part="p", databases=rows)], ["b", "a"])
        self.assertEqual([(d, [r["path"] for _, r in pairs]) for d, pairs in out],
                         [("b", ["x/b_1_1.db", "x/b_9_9.db"]), ("a", ["x/a_5_5.db"])])
        self.assertEqual(drives.packed(out[0][1]), 10)

    def test_downloads_survive_a_bad_network_and_a_restart(self):
        data, part, rows, _ = archive([f"d{i}_1_{k}.db" for i in range(4) for k in range(2)], size=300_000)
        plan = [(f"d{i}", [(part, r) for r in rows[2*i:2*i+2]]) for i in range(4)]
        calls = []

        def get(url, start, size, identity):
            calls.append(start)
            if len(calls) in (3, 4, 11):
                raise URLError("gone")
            return data[start:start+size], identity

        def once(fn, *args):  # without the frozen retry, so that bring() has to cope
            return fn(*args)
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.inv, "fetch", get), patch.object(batch, "retry", once), \
                patch.object(drives, "PAUSE", .01):
            out = Path(tmp)
            (out/"chunks").mkdir()
            first = drives.fetch_all(plan[:2], "map", "k", out, workers=3, make=rebuild)
            self.assertEqual([r["parent"] for r in first], ["d0", "d1"])
            before = len(calls)
            both = drives.fetch_all(plan, "map", "k", out, workers=3, ahead=1, make=rebuild)
            self.assertEqual([r["parent"] for r in both], ["d0", "d1", "d2", "d3"])
            self.assertEqual(both[:2], first)
            self.assertTrue(all(r["sizes"] == [300_000]*2 for r in both))
            self.assertGreaterEqual(min(calls[before:]), rows[4]["header"])  # nothing of the first two again
            self.assertFalse([p for p in (out/"chunks").rglob("*") if p.is_file()])

    def test_the_manifest_lists_every_drive_and_refuses_a_clip_twice(self):
        def prepared(tokens):
            for name, t in tokens.items():
                (drives.OUT/name).mkdir(parents=True, exist_ok=True)
                np.savez(drives.OUT/name/"replay.npz", T=np.array(t, str), S=np.array([f"s{x}" for x in t], str))
            return [dict(parent=name, clips=len(t), scenes=len(t)+1, databases=1, hashes={}) for name, t in tokens.items()]
        with tempfile.TemporaryDirectory() as tmp, patch.object(drives, "ROOT", Path(tmp)), patch.object(drives, "OUT", Path(tmp)/"out"), \
                patch.object(freeze, "ready", lambda p: "key"), patch.object(drives, "directory", lambda: []), \
                patch.object(drives, "plan", lambda parts: []), patch.object(drives, "room", lambda: 60e9):
            (Path(tmp)/"results").mkdir()
            with patch.object(drives, "fetch_all", lambda *a, **k: prepared(dict(a=["1", "2"], b=[], c=["3"]))):
                self.assertIn("3 drives, 3 clips ready", quiet(drives.fetch, "map"))
                quiet(drives.fetch, "map")  # the same again is accepted
            made = json.loads((Path(tmp)/drives.MANIFEST).read_text())
            self.assertEqual((made["freeze"], made["clips"], made["scenes"], [r["parent"] for r in made["drives"]]), ("key", 3, 6, ["a", "b", "c"]))
            for tokens, reason in ((dict(a=["1", "2"], b=["2"]), "Duplicate"), (dict(a=["1"]), "differ from the manifest")):
                with patch.object(drives, "fetch_all", lambda *a, **k: prepared(tokens)), self.assertRaisesRegex(ValueError, reason):
                    quiet(drives.fetch, "map")
            with patch.object(drives, "room", lambda: 30e9), self.assertRaisesRegex(ValueError, "Only 30 GB"):
                quiet(drives.fetch, "map")

    def test_a_missing_file_or_a_full_disk_stops_at_once(self):
        _, part, rows, _ = archive(["a_1_2.db"], size=1000)
        running = SimpleNamespace(is_set=lambda: False, wait=lambda t: self.fail("waited"))
        for reason in (HTTPError("u", 404, "no", None, None), OSError(28, "No space left on device")):
            def broken(*args):
                raise reason
            with tempfile.TemporaryDirectory() as tmp, patch.object(batch.inv, "fetch", broken), \
                    patch.object(batch, "retry", lambda fn, *a: fn(*a)), self.assertRaises(type(reason)):
                drives.bring(part, rows[0], Path(tmp), running)
        stopped = SimpleNamespace(is_set=lambda: True, wait=lambda t: True)
        self.assertEqual(drives.bring(part, rows[0], Path("nowhere"), stopped), 0)


class Freeze(unittest.TestCase):
    def test_a_change_is_named(self):
        files = {p: "x" for p in freeze.FILES}
        now = dict(files=files, drives=["a"], drivers={"slow": 1}, rules={})
        with patch.object(freeze, "state", lambda: now), patch.object(freeze, "ROOT", Path(__file__).parent), \
                patch.object(freeze, "FREEZE", "plan.md"), patch.object(freeze, "sha", lambda p: "key"):
            with patch.object(freeze, "read", lambda p: json.loads(json.dumps(now))):
                self.assertEqual(freeze.check(), "key")
            for change in (dict(now, files=dict(files, **{"v7/plan.md": "y"})), dict(now, drives=["b"]), dict(now, drivers={"slow": 2})):
                with patch.object(freeze, "read", lambda p: change), self.assertRaisesRegex(ValueError, "Changed since the freeze"):
                    freeze.check()

    def test_unpublished_and_unreachable_are_told_apart(self):
        def fail(reason):
            def published(paths):
                raise reason
            return published
        with patch.object(freeze, "published", fail(ValueError("Unpublished v7/plan.md"))), self.assertRaisesRegex(SystemExit, "Push the plan"):
            freeze.public()
        with patch.object(freeze, "published", fail(subprocess.CalledProcessError(128, "git"))), patch("time.sleep"), \
                self.assertRaisesRegex(SystemExit, "does not answer"):
            freeze.public()

    def test_the_frozen_files_exist_and_hold_the_plan(self):
        state = freeze.state()
        self.assertIn("v7/plan.md", state["files"])
        self.assertEqual(state["drivers"]["reacting"]["headway"], 1.5)
        self.assertEqual(len(state["drives"]), 50)


def outcomes(n=600, parents=12, seed=0, **rates):
    """d, cohorts and per-clip values with the given overlap rates per (mode, system); all else alike."""
    rng = np.random.default_rng(seed)
    parent = np.repeat([f"d{i:02d}" for i in range(parents)], n//parents)
    d = dict(parent=parent, T=np.arange(n).astype(str))
    g = {k: np.arange(n) % 5 == i for i, k in enumerate(("hold", "near", "rolling", "start", "moving"))}
    g.update(all=np.ones(n, bool), on_map=np.ones(n, bool))
    values, draw = {}, rng.random(n)
    for mode in score.EVERY:
        for system in score.SYSTEMS:
            rate = rates.get(f"{mode}_{system}", .1)
            for s in score.SEEDS:
                one = {k: np.full(n, .5) for k in score.FIELDS}
                one["overlap"] = (draw < rate).astype(float)
                values[mode, system, s] = one
    return d, g, values


GOOD = dict(recorded_R0=.30, recorded_R1=.20, recorded_P=.12, reacting_R0=.18, reacting_R1=.04, reacting_P=.12)


class Rules(unittest.TestCase):
    def words(self, change=None, **rates):
        d, g, values = outcomes(**{**GOOD, **rates})
        for s in score.SEEDS:
            for metric, delta in (change or {}).items():
                values["reacting", "R1", s][metric] = values["reacting", "R1", s][metric]+delta
        criteria, words = score.verdicts(d, g, values)
        return criteria, words

    def test_everything_as_expected(self):
        criteria, words = self.words()
        self.assertEqual(words, dict(C1="confirmed", C2="confirmed", C3="confirmed"))
        self.assertEqual([c[1] for c in criteria], ["primary", "G1", "G2", "G3", "G4", "recorded", "reacting", "primary"])
        self.assertTrue(all(c[-1] for c in criteria))

    def test_each_guard_alone_rejects(self):
        for metric, delta, label in (("reaches_2m", .016, "G1"), ("off_map", .006, "G2"), ("mean_error", .051, "G3"), ("reaches_2m", -.021, "G4")):
            criteria, words = self.words({metric: delta})
            self.assertEqual(words["C1"], "rejected", label)
            self.assertEqual([c[1] for c in criteria if c[0] == "C1" and not c[-1]], [label])
            self.assertEqual((words["C2"], words["C3"]), ("descriptive", "descriptive"))

    def test_the_order_of_the_claims(self):
        self.assertEqual(self.words(reacting_R1=.18)[1], dict(C1="not confirmed", C2="descriptive", C3="descriptive"))
        self.assertEqual(self.words(recorded_P=.20)[1], dict(C1="confirmed", C2="not confirmed", C3="descriptive"))
        self.assertEqual(self.words(reacting_P=.04)[1], dict(C1="confirmed", C2="not confirmed", C3="descriptive"))
        self.assertEqual(self.words(reacting_R1=.10, reacting_P=.14)[1], dict(C1="confirmed", C2="confirmed", C3="not confirmed"))

    def test_the_rules_are_those_of_the_plan(self):
        plan = (Path(__file__).parent/"plan.md").read_text(encoding="utf-8")
        for text in ("上端 ≤ +1.5 个百分点", "估计值 ≤ +0.5 个百分点", "估计值 ≤ +0.05 m", "估计值 ≥ −2 个百分点", "取前 50 段", "20261212"):
            self.assertIn(text, plan)
        self.assertEqual([c[-1] for c in score.C1], [0., .015, .005, .05, -.02])
        self.assertEqual(loop.MODES["reacting"], loop.Driver())
        self.assertEqual((loop.Driver().gap, loop.Driver().headway, loop.Driver().accel, loop.Driver().decel), (1., 1.5, 1., 2.))


class EndToEnd(unittest.TestCase):
    """Three invented drives through run_job, status and report, with stand-ins for maps and planners."""
    bad = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        d = clips()
        d["poses"][:2, :, :2] = d["poses"][:2, 4:5, :2]  # two recorded holds
        for name in ("results", "cache"):
            (self.tmp/name).mkdir()
        records = old.as_drives(d, signals(self.tmp, d), [()]*6, self.tmp/"cache")
        records.insert(1, dict(parent="empty", clips=0, hashes={}))  # a drive without a usable clip has nothing to replay
        (self.tmp/drives.MANIFEST).write_text(json.dumps(dict(freeze="k", clips=6, drives=records)))
        city, load = SimpleNamespace(rings=[SQUARE]), lambda p: json.loads((self.tmp/p).read_bytes())
        for target, name, value in ((score, "ROOT", self.tmp), (old, "ROOT", self.tmp), (score, "RUNS", self.tmp/"runs"),
                                    (score, "System", ToySystem), (score, "City", lambda *a: city), (drives, "OUT", self.tmp/"cache"),
                                    (score, "stamp", lambda: "id"), (score, "read", load), (freeze, "check", lambda: "k")):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_run_resume_and_report(self):
        for job in score.JOBS:
            printed = quiet(score.run_job, *job, "map", "id")
            self.assertNotIn("overlap", printed)
        self.assertIn("Replays complete", quiet(score.status))
        path = score.output("R0", 17, "reacting", 0, "a")
        before = path.stat().st_mtime_ns
        quiet(score.run_job, "R0", 17, "reacting", "map", "id")
        self.assertEqual(path.stat().st_mtime_ns, before)
        with self.assertRaisesRegex(ValueError, "another run"):
            score.run_job("R0", 17, "reacting", "map", "other")
        with np.load(path) as z, np.load(score.output("R0", 17, "recorded", 0, "a")) as y:
            self.assertEqual(z["trace"].shape, (2, 61, 6))
            self.assertEqual((str(z["mode"]), str(y["mode"])), ("reacting", "recorded"))
            self.assertFalse(y["reacted"].any())
        text = quiet(score.report)
        for word in ("C1: ", "C2: ", "C3: ", "reacting", "Overlap, %"):
            self.assertIn(word, text)
        record = json.loads((self.tmp/"results/v7_run.json").read_text())
        self.assertEqual((record["clips"], record["drives"]), (6, 3))
        quiet(score.report)  # the same result again is accepted
        (self.tmp/"results/v7_decision.csv").write_text("changed")
        with self.assertRaises(SystemExit):
            quiet(score.report)

    def test_the_time_left_counts_dear_parts_more(self):
        quiet(score.run_job, *score.JOBS[0], "map", "id")
        ticks = iter([False, False, True])
        class Over:
            def wait(self, t):
                quiet(score.run_job, *score.JOBS[1], "map", "id")
                return next(ticks)
        printed = quiet(score.watch, Over())
        self.assertIn(f"6 of {3*len(score.JOBS)} drive replays, about", printed)

    def test_report_needs_every_replay(self):
        for job in score.JOBS[:-1]:
            quiet(score.run_job, *job, "map", "id")
        self.assertIn("\n3 replays to go", quiet(score.status))
        with self.assertRaisesRegex(ValueError, "Missing"):
            quiet(score.report)

    def test_nothing_new_is_replayed_before_the_check(self):
        inline = lambda jobs, tasks: ((n, fn(*args)) for n, (fn, *args) in enumerate(tasks))
        names = ["a", "empty", "b", "c"]
        with patch.object(freeze, "gate", lambda p: "k"), patch.object(freeze, "public", lambda: "tip"), patch.object(freeze, "ROOT", self.tmp), \
                patch.object(freeze, "read", score.read), patch.object(old, "pooled", inline), patch.object(drives, "chosen", lambda: names), \
                patch.object(score, "repeat", lambda name, p: dict(exact=1., close=1., clips=3, passed=name != self.bad)):
            with self.assertRaisesRegex(ValueError, "check MAP"):
                quiet(score.run, "map")
            self.bad = "G"
            with self.assertRaisesRegex(ValueError, "do not repeat"):
                quiet(score.check, "map")
            with self.assertRaisesRegex(ValueError, "check MAP"):
                quiet(score.run, "map")
            self.bad = None
            quiet(score.check, "map")
            self.assertIn("Already passed", quiet(score.check, "map"))
            printed = quiet(score.run, "map")
            self.assertIn("Replaying 3 drives", printed)
            self.assertIn("Replays complete", printed)
            with patch.object(freeze, "gate", lambda p: "other"), self.assertRaisesRegex(ValueError, "check MAP"):
                quiet(score.run, "map")

    def test_without_reactions_the_result_is_that_of_round_9(self):
        record = json.loads((self.tmp/drives.MANIFEST).read_bytes())["drives"][2]
        d, lights, routes = old.load_drive(self.tmp/"cache"/record["parent"], record)
        for name in score.SYSTEMS:
            made = ToySystem(name, 17, SimpleNamespace(rings=[SQUARE]))
            want, got = made.replay(d, lights, routes), loop.replay(made, d, lights, routes, "recorded")
            for k in ("trace", "side", *score.METRICS):
                np.testing.assert_array_equal(got[k], want[k])


if __name__ == "__main__":
    unittest.main()
