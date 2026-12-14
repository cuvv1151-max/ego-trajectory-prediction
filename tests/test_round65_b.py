import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import round65_cue, round65_prepare, round65_signal
from experiments.history55 import METRICS, SEEDS

DIGEST = "test-split"
from experiments.singapore_freeze import encode, sha
from experiments.singapore_prepare import extract
from tests.test_singapore_round6b import NAME, database, empty


class CueTests(unittest.TestCase):
    def test_auc_matches_pairwise_definition_with_ties(self):
        rng = np.random.default_rng(0)
        score, y = rng.integers(0, 5, 60).astype(float), rng.random(60) < .3
        pairs = [(a > b) + .5*(a == b) for a in score[y] for b in score[~y]]
        self.assertAlmostEqual(round65_cue.auc(score, y), np.mean(pairs))
        with self.assertRaises(ValueError):
            round65_cue.auc(score, np.zeros(60, bool))

    def test_folds_keep_drives_together_and_are_balanced(self):
        parent = np.repeat([f"d{i}" for i in range(20)], 7)
        fold = round65_cue.folds(parent)
        for p in set(parent):
            self.assertEqual(len(set(fold[parent == p])), 1)
        self.assertEqual(sorted(np.bincount([fold[parent == p][0] for p in sorted(set(parent))])), [5, 5, 5, 5])
        np.testing.assert_array_equal(fold, round65_cue.folds(parent))

    def test_informative_cue_passes_and_noise_stops(self):
        rng = np.random.default_rng(1)
        n = 800
        parent = np.repeat([f"d{i}" for i in range(40)], n//40)
        y = rng.random(n) < .2
        x = rng.normal(size=(n, 14))
        noise = rng.normal(size=(n, len(round65_cue.CANDIDATES)))
        cue = noise.copy()
        cue[:, 3] = y + rng.normal(0, .3, n)
        good = round65_cue.evaluate(x, cue, y, parent)
        bad = round65_cue.evaluate(x, noise, y, parent)
        self.assertEqual(good["verdict"], "feasible")
        self.assertGreater(good["auc_with_cues"], .9)
        self.assertEqual(bad["verdict"], "stop")
        self.assertLess(bad["auc_with_cues"], .65)
        self.assertEqual((good["starts"], good["holds"], good["drives"]), (int(y.sum()), int((~y).sum()), 40))
        lo, hi = good["interval_with_cues"]
        self.assertLessEqual(lo, good["auc_with_cues"])
        self.assertGreaterEqual(hi, good["auc_with_cues"])

    def test_situations_take_stopped_starts_and_holds_without_lead(self):
        n = 6
        poses = np.zeros((n, 65, 3))
        times = np.tile((np.arange(65)-4)*.1, (n, 1))
        poses[[0, 1], 5:, 0] = np.linspace(0, 6, 60)   # starts
        poses[4, :, 0] = np.arange(65)*.2               # moving
        x = np.zeros((n, 14))
        x[1, 5] = 1                                      # start with a lead vehicle
        d = dict(poses=poses, times=times)
        with patch.object(round65_cue, "initial_features", lambda d: x):
            use, start, _ = round65_cue.situations(d)
        np.testing.assert_array_equal(use, [True, False, True, True, False, True])
        np.testing.assert_array_equal(start[use], [True, False, False, False])


class SecondGateTests(unittest.TestCase):
    def test_opens_only_when_stopped_without_lead_and_above_threshold(self):
        k = 14 + len(round65_cue.CANDIDATES)
        gate = dict(mu=np.zeros(k), sd=np.ones(k), b=np.r_[0., np.zeros(k-1), 5.], cut=np.array([.5, .9]))
        x = np.zeros((4, 14))
        c = np.zeros((4, len(round65_cue.CANDIDATES)))
        c[:, -1] = [1, 1, 1, -1]
        x[1, 0] = .3          # rolling
        x[2, 5] = 1           # lead vehicle present
        np.testing.assert_array_equal(round65_signal.second(x, c, gate), [True, False, False, False])

    def test_report_compares_with_the_switch_by_drive(self):
        rng = np.random.default_rng(4)
        n = 48
        poses = np.zeros((n, 17, 3))
        poses[::2, 4:, 0] = np.arange(13)[None]*1.
        times = np.tile(np.arange(-4, 13)*.5, (n, 1))
        d = dict(T=np.arange(n), parent=np.repeat(np.array(list("abcdef")), 8), poses=poses, times=times)
        x = np.zeros((n, 14))
        x[:12, 5] = 1
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for s in SEEDS:
                base = {k: rng.integers(0, 2, n).astype(float) for k in METRICS}
                np.savez(tmp/f"switch_{s}.npz", split=DIGEST, T=d["T"], **base)
                cue = dict(base, reaches_2m=np.where(np.arange(n) % 2 == 0, 1., base["reaches_2m"]))
                np.savez(tmp/f"cue_{s}.npz", split=DIGEST, T=d["T"], extra=np.zeros((n, 12), bool), **cue)
            with patch.object(round65_signal, "data", lambda city: d), patch.object(round65_signal, "digest", lambda: DIGEST), \
                 patch.object(round65_signal, "initial_features", lambda d: x), \
                 patch.object(round65_signal, "baseline", lambda v, s, c: tmp/f"switch_{s}.npz"), \
                 patch.object(round65_signal, "output", lambda s, c: tmp/f"cue_{s}.npz"), \
                 patch.object(round65_signal, "RESULTS", tmp), patch("builtins.print"):
                round65_signal.report("boston")
            import csv
            with (tmp/"round65_cue_boston.csv").open(encoding="utf-8") as f:
                rows = {(r["seeds"], r["cohort"], r["metric"]): r for r in csv.DictReader(f)}
        near = rows["all_seeds", "near_no_lead", "reaches_2m"]
        self.assertEqual(int(near["clips"]), 18)
        self.assertEqual(float(near["cue"]), 1.)
        self.assertGreaterEqual(float(near["difference"]), 0)
        self.assertEqual(float(rows["all_seeds", "hold", "reaches_2m"]["difference"]), 0.)


def signal_database():
    db = database()
    db.execute("create table traffic_light_status(lidar_pc_token blob, lane_connector_id integer, status text)")
    for i in (0, 4, 9, 50):
        db.execute("insert into traffic_light_status values(?,?,?)", (b"s1"+bytes([i]), 7, "red"))
    db.execute("insert into traffic_light_status values(?,?,?)", (b"s2"+bytes([0]), 7, "green"))
    db.execute("insert into traffic_light_status values(?,?,?)", (b"s1"+bytes([4]), None, "green"))
    return db


class PrepareTests(unittest.TestCase):
    def test_signal_rows_follow_the_extracted_episodes(self):
        acc = empty()
        acc["signals"] = []
        db = signal_database()
        extract(db, NAME, "sg-one-north", acc)
        round65_prepare.signal_rows(db, 0, acc)
        # Raw frames 0 and 50 are decision frames 0 and 10 (history every 0.5 s, then every 0.5 s
        # of the 0.1 s future); frames 4 and 9 are not sampled, the short scene s2 was rejected
        # and the status without a connector is dropped.
        self.assertEqual(acc["signals"], [(0, 0, 7, "red"), (0, 10, 7, "red")])

    def test_out_of_step_signal_frames_are_refused(self):
        acc = empty()
        acc["signals"] = []
        db = signal_database()
        extract(db, NAME, "sg-one-north", acc)
        acc["T"][0] = "other"
        with self.assertRaises(ValueError):
            round65_prepare.signal_rows(db, 0, acc)

    def setup_split(self, tmp):
        selection = dict(chosen=["c1"], reserve=[f"d{i}" for i in range(160)], inventory="x", freeze="y")
        local = dict(development=selection["reserve"][:100], holdout=selection["reserve"][100:150],
                     untouched=selection["reserve"][150:])
        (tmp/"round65_split.json").write_text(encode(local))
        record = dict(selection_sha256=sha(encode(selection).encode()),
                      sha256={k: sha(encode(v).encode()) for k, v in local.items()})
        (tmp/"public.json").write_text(json.dumps(record))
        return selection

    def test_parts_are_checked_and_holdout_is_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            selection = self.setup_split(tmp)
            env = [patch.object(round65_prepare, "checked_selection", lambda: ({}, selection, {"parent": []})),
                   patch.object(round65_prepare, "LOCAL", tmp), patch.object(round65_prepare, "SPLIT", tmp/"public.json"),
                   patch.object(round65_prepare, "LOCK", tmp/"lock.json")]
            for e in env:
                e.start()
            try:
                self.assertEqual(round65_prepare.drives("development")[3], selection["reserve"][:100])
                with self.assertRaises(ValueError):
                    round65_prepare.drives("holdout")
                (tmp/"lock.json").write_text("{}")
                self.assertEqual(round65_prepare.drives("holdout")[3], selection["reserve"][100:150])
                local = json.loads((tmp/"round65_split.json").read_text())
                local["development"][0] = "c1"
                (tmp/"round65_split.json").write_text(encode(local))
                with self.assertRaises(ValueError):
                    round65_prepare.drives("development")
            finally:
                for e in env:
                    e.stop()


if __name__ == "__main__":
    unittest.main()
