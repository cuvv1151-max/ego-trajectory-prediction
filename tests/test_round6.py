import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import round6, round6_report
from experiments.round6 import METRICS, MODES, PARTS, SEEDS


class Workspace:
    """Temporary repository with every file the round 6 lock fingerprints."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        repo = Path(self.tmp.name)
        self.repo = repo
        self.dir = repo/"artifacts"/"neighbors"
        self.root = repo/"artifacts"/"multicity"
        for folder in (self.dir, repo/"docs", repo/"results", *(self.root/p for p in PARTS)):
            folder.mkdir(parents=True, exist_ok=True)
        (repo/"docs"/"round6_protocol.md").write_bytes(b"protocol\nv1\n")
        self.patches = [patch.object(round6, k, v) for k, v in dict(
            REPO=repo, DIR=self.dir, ROOT=self.root, PROTOCOL=repo/"docs"/"round6_protocol.md",
            PUBLIC=repo/"results"/"round6_lock.json", LOCK=self.dir/"round6_lock.json",
            digest=lambda: "split-1").items()]
        for f in self.files():
            f.write_bytes(f.name.encode())
        self.quiet = contextlib.redirect_stdout(io.StringIO())

    def files(self):
        with patch.object(round6, "DIR", self.dir), patch.object(round6, "ROOT", self.root):
            return round6.inputs_used()

    def __enter__(self):
        for p in self.patches:
            p.start()
        self.quiet.__enter__()
        return self

    def __exit__(self, *exc):
        self.quiet.__exit__(*exc)
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()


class LockTests(unittest.TestCase):
    def test_protocol_hash_ignores_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.md", Path(tmp)/"b.md"
            a.write_bytes(b"line one\nline two\n")
            b.write_bytes(b"line one\r\nline two\r\n")
            self.assertEqual(round6.text_hash(a), round6.text_hash(b))

    def test_lock_then_check(self):
        with Workspace() as w:
            round6.lock()
            locked = json.loads(round6.LOCK.read_text(encoding="utf-8"))
            self.assertEqual(locked, json.loads(round6.PUBLIC.read_text(encoding="utf-8")))
            self.assertEqual(len(locked["files"]), 1 + 4*len(SEEDS) + len(PARTS) + len(PARTS)*len(SEEDS))
            self.assertIn("artifacts/multicity/test0/replay.npz", locked["files"])
            self.assertEqual(round6.check_lock(), round6.stamp(locked))
            self.assertTrue(round6.status())
            round6.lock()                                   # re-running with nothing changed is fine
            (w.dir/"h57_17.pt").write_bytes(b"changed")
            self.assertFalse(round6.status())

    def test_any_change_after_lock_blocks_replay(self):
        with Workspace() as w:
            round6.lock()
            (w.dir/"h58_hard_37.pt").write_bytes(b"retrained")
            with self.assertRaises(SystemExit) as e:
                round6.check_lock()
            self.assertIn("files:artifacts/neighbors/h58_hard_37.pt", str(e.exception))
            with self.assertRaises(SystemExit):
                round6.lock()

    def test_protocol_edit_and_missing_public_copy_block_replay(self):
        with Workspace():
            round6.lock()
            round6.PROTOCOL.write_bytes(b"protocol\nv2\n")
            with self.assertRaises(SystemExit) as e:
                round6.check_lock()
            self.assertIn("protocol", str(e.exception))
        with Workspace():
            round6.lock()
            round6.PUBLIC.unlink()
            with self.assertRaises(SystemExit):
                round6.check_lock()

    def test_code_edit_after_lock_blocks_replay(self):
        with Workspace() as w:
            source = w.repo/"experiments"/"replay.py"
            source.parent.mkdir()
            source.write_bytes(b"def step(): return 1\n")
            with patch.object(round6, "CODE", [source]):
                round6.lock()
                source.write_bytes(b"def step(): return 1\r\n")    # line endings alone change nothing
                round6.check_lock()
                source.write_bytes(b"def step(): return 2\n")
                with self.assertRaises(SystemExit) as e:
                    round6.check_lock()
            self.assertIn("code:experiments/replay.py", str(e.exception))

    def test_replay_code_is_fingerprinted(self):
        names = {Path(f).name for f in round6.CODE}
        self.assertTrue({"round6.py", "round6_report.py", "history59.py", "history55.py"} <= names)
        self.assertTrue(any(Path(f).parent.name == "simulation" for f in round6.CODE))

    def test_outputs_without_lock_are_refused(self):
        with Workspace() as w:
            (w.dir/"r6_test0_hard_17.npz").write_bytes(b"x")
            with self.assertRaises(SystemExit):
                round6.lock()

    def test_missing_inputs_are_listed(self):
        with Workspace() as w:
            (w.root/"eval_test1_73.npz").unlink()
            with self.assertRaises(SystemExit) as e:
                round6.manifest()
            self.assertIn("eval_test1_73.npz", str(e.exception))


class FakeMix:
    def __init__(self, gate, seed, path, name):
        self.layers = [None, {"ring": 1}, [2]]

    def plan(self, mode, pose, raw, actors):
        n = len(pose)
        step = len(self.active)
        self.active.append(np.arange(n) % 3 == 0)
        w = np.full(n, {"hard": 0., "weighted": 1., "switch": .5}[self.variant], np.float32)
        self.weights.append(w)
        self.world.append(np.full((n, 6, 2), float(step)))
        plan = np.zeros((n, 6, 2))
        if step == 0:
            self.first = plan
        return plan


def fake_run(policy, mode, warm, ts, boxes, offsets):
    for _ in range(12):
        policy.plan(mode, warm[:, -1], None, None)
    return np.zeros((len(warm), 61, 3))


def fake_stats(trace, d, rings):
    n = len(trace)
    return {k: np.linspace(0, 1, n) for k in METRICS}


class ReplayTests(unittest.TestCase):
    def test_every_clip_is_replayed_once_per_mode(self):
        with Workspace() as w:
            n = 9
            d = dict(T=np.arange(n), parent=np.repeat(["a", "b", "c"], 3), poses=np.zeros((n, 65, 3)),
                     times=np.zeros((n, 65)), boxes=np.zeros((0, 4)), offsets=np.zeros(n+1, int))
            np.savez(w.dir/"h55_gate.npz", split="split-1", drives=np.array(["x", "y"]))
            with patch.object(round6, "check_lock", lambda: "lock-1"), \
                 patch.object(round6, "load", lambda part: d), patch.object(round6, "Mix", FakeMix), \
                 patch.object(round6, "restore", lambda *a: None), patch.object(round6, "run", fake_run), \
                 patch.object(round6, "stats", fake_stats):
                round6.evaluate(Path("map.gpkg"), "test0", 17)
                saved = {m: dict(np.load(round6.output("test0", m, 17))) for m in MODES}
                for m, z in saved.items():
                    self.assertEqual((z["mode"].item(), z["lock"].item(), z["part"].item()), (m, "lock-1", "test0"))
                    self.assertEqual(z["active"].shape, (n, 12))
                    self.assertEqual(z["revision"].shape, (n, 11))
                    np.testing.assert_array_equal(z["T"], d["T"])
                self.assertEqual(saved["switch"]["weight"][0, 0], .5)
                stamp = round6.output("test0", "hard", 17).stat().st_mtime_ns
                round6.evaluate(Path("map.gpkg"), "test0", 17)      # complete: nothing is rewritten
                self.assertEqual(round6.output("test0", "hard", 17).stat().st_mtime_ns, stamp)
                self.assertFalse(list(w.dir.glob("*.partial")))

    def test_gate_trained_on_test_drives_is_refused(self):
        with Workspace() as w:
            d = dict(T=np.arange(3), parent=np.array(["a", "a", "b"]))
            np.savez(w.dir/"h55_gate.npz", split="split-1", drives=np.array(["b"]))
            with patch.object(round6, "check_lock", lambda: "lock-1"), patch.object(round6, "load", lambda p: d):
                with self.assertRaises(AssertionError):
                    round6.evaluate(Path("map.gpkg"), "test0", 17)


def synthetic_part(rng, part, drives=12, per=20):
    """Clips with every cohort: speed sets near/rolling/moving, logged peak sets start/hold/creep."""
    n = drives*per
    speed = rng.choice([0.0, 0.05, 0.2, 0.4, 1.5], n)
    peak = rng.choice([0.2, 1.0, 3.0], n)
    times = np.tile(np.r_[[-2, -1.5, -1, -.5], np.arange(61)*.1], (n, 1))
    x = np.zeros((n, 65))
    x[:, :4] = speed[:, None]*times[:, :4]
    x[:, 4:] = peak[:, None]*np.linspace(0, 1, 61)
    poses = np.stack([x, np.zeros_like(x), np.zeros_like(x)], 2)
    return dict(T=np.array([f"{part}-{i}" for i in range(n)]), poses=poses, times=times,
                parent=np.repeat([f"{part}-drive{j}" for j in range(drives)], per))


class ReportTests(unittest.TestCase):
    def build(self, w, scenario):
        rng = np.random.default_rng(3)
        parts = {p: synthetic_part(rng, p) for p in PARTS}
        for part, d in parts.items():
            g = round6_report.cohorts(d)
            n = len(d["T"])
            for seed in SEEDS:
                base = {k: rng.random(n) for k in ("mean_error", "final_error")}
                base.update(off_map=(rng.random(n) < .05).astype(float), overlap=(rng.random(n) < .1).astype(float),
                            reaches_2m=(rng.random(n) < .4).astype(float))
                for mode in MODES:
                    z = {k: v.copy() for k, v in base.items()}
                    if mode != "hard" and scenario in ("gain", "harm"):
                        z["reaches_2m"][g["rolling"]] = 1.
                    if mode == "switch" and scenario == "harm":
                        z["reaches_2m"][g["hold"]] = 1.
                    np.savez(round6.output(part, mode, seed), seed=seed, mode=mode, part=part, split="split-1",
                             lock="lock-1", T=d["T"], **z)
                np.savez(w.root/f"eval_{part}_{seed}.npz", T=d["T"], split="split-1",
                         **{"student/"+k: v for k, v in base.items()})
        return parts

    def run_report(self, scenario):
        with Workspace() as w:
            parts = self.build(w, scenario)
            saved = {}
            with patch.object(round6_report, "check_lock", lambda: "lock-1"), \
                 patch.object(round6_report, "load", lambda p: parts[p]), \
                 patch.object(round6_report, "ROOT", w.root), \
                 patch.object(round6_report, "digest", lambda: "split-1"), \
                 patch.object(round6_report, "save", lambda name, header, rows: saved.update({name: rows})):
                result = round6_report.main()
            return result, saved

    def test_clear_gain_is_confirmed(self):
        result, saved = self.run_report("gain")
        self.assertEqual(result, "confirmed")
        decision = {r[0]: r for r in saved["round6_decision"]}
        self.assertTrue(decision["P1"][6] and decision["P2"][6])
        self.assertEqual(decision["G1"][5], 0.)
        systems = {r[2] for r in saved["round6_scores"]}
        self.assertEqual(systems, {"hard", "weighted", "switch", "student"})

    def test_no_difference_is_not_confirmed(self):
        result, saved = self.run_report("same")
        self.assertEqual(result, "not confirmed")
        row = next(p for p in saved["round6_pairs"] if p[:4] == ["hold", "mean_error", "switch", "hard"])
        lower, tied, higher = row[7:10]
        self.assertEqual((lower, higher), (0, 0))
        self.assertGreater(tied, 0)

    def test_more_false_departures_is_rejected(self):
        result, _ = self.run_report("harm")
        self.assertEqual(result, "rejected")

    def test_verdict_and_tie_counts(self):
        self.assertEqual(round6_report.verdict(dict(P1=True, P2=True, G1=True, G2=True)), "confirmed")
        self.assertEqual(round6_report.verdict(dict(P1=False, P2=True, G1=True, G2=True)), "not confirmed")
        self.assertEqual(round6_report.verdict(dict(P1=True, P2=True, G1=False, G2=True)), "rejected")
        self.assertEqual(round6_report.verdict(dict(P1=False, P2=False, G1=True, G2=True)), "rejected")
        diff = np.array([-1., -1., 1e-9, -1e-9, 2., 2.])
        parent = np.array(["a", "a", "b", "b", "c", "c"])
        self.assertEqual(round6_report.contrast(diff, parent)[3:], [1, 1, 1])

    def test_rules_match_protocol(self):
        text = Path(round6.__file__).resolve().parents[1].joinpath("docs", "round6_protocol.md").read_text(encoding="utf-8")
        self.assertIn("Upper interval bound ≤ +1.5 percentage points", text)
        self.assertIn("Lower interval bound > 0", text)
        self.assertEqual([r[-1] for r in round6_report.RULES], [0.0, 0.015, 0.005, 0.005])


if __name__ == "__main__":
    unittest.main()
