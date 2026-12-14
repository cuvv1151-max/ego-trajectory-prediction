import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import round7_mpc as r7
from experiments.history55 import SEEDS
from src.models import mpc

DIGEST = "test-split"
HEAD = ["config", "seeds", "cohort", "metric", "clips", "drives", "R0", "mpc", "difference", "low", "high",
        "drives_lower", "drives_tied", "drives_higher"]


def write(path, values):
    """values[name] = (overlap difference, overlap rate, hold high, off_map diff, mean_error diff, near diff)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for name, (dov, rate, hold, doff, dme, dnear) in values.items():
            w.writerow([name, "all_seeds", "all", "overlap", 10, 5, .05, rate, dov, dov-.01, dov+.01, 0, 0, 0])
            w.writerow([name, "all_seeds", "hold", "reaches_2m", 10, 5, .02, .02, 0, 0, hold, 0, 0, 0])
            w.writerow([name, "all_seeds", "all", "off_map", 10, 5, .05, .05, doff, 0, 0, 0, 0, 0])
            w.writerow([name, "all_seeds", "all", "mean_error", 10, 5, 2, 2, dme, 0, 0, 0, 0, 0])
            w.writerow([name, "all_seeds", "near", "reaches_2m", 10, 5, .4, .4, dnear, 0, 0, 0, 0, 0])
            w.writerow([name, "seed_17", "all", "overlap", 10, 5, .05, .9, 9, 9, 9, 0, 0, 0])


class ChooseTests(unittest.TestCase):
    def run_choose(self, boston, singapore):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write(tmp/"round7_mpc_boston.csv", boston)
            write(tmp/"round7_mpc_singapore.csv", singapore)
            with patch.object(r7, "RESULTS", tmp), patch.object(r7, "CHOICE", tmp/"choice.json"), patch("builtins.print"):
                r7.choose()
                return json.loads((tmp/"choice.json").read_text())

    def test_lowest_average_overlap_among_configs_passing_in_both_cities(self):
        ok = (-.01, .04, .01, 0., 0., 0.)
        boston = {n: ok for n in r7.NAMES[1:]}
        singapore = dict(boston)
        boston["mpc1"] = (-.02, .02, .01, 0., 0., 0.)
        singapore["mpc1"] = (-.02, .02, .01, 0., .06, 0.)      # fails G3 in Singapore
        boston["mpc2"] = (-.015, .03, .01, 0., 0., 0.)
        singapore["mpc2"] = (-.015, .03, .01, 0., 0., -.01)
        record = self.run_choose(boston, singapore)
        self.assertNotIn("mpc1", record["qualifying"])
        self.assertEqual(record["chosen"], "mpc2")
        self.assertEqual(record["executor"], "mpc")
        self.assertEqual(record["config"], mpc.GRID[2])

    def test_pursuit_is_kept_when_nothing_qualifies(self):
        bad = {n: (.01, .05, .01, 0., 0., 0.) for n in r7.NAMES[1:]}
        record = self.run_choose(bad, bad)
        self.assertEqual((record["chosen"], record["executor"], record["qualifying"]), (None, "pursuit", []))

    def test_guardrail_edges(self):
        edge = {n: (-.001, .04, .015, .005, .05, -.02) for n in r7.NAMES[1:]}
        self.assertEqual(len(self.run_choose(edge, edge)["qualifying"]), 8)
        over = {n: (-.001, .04, .0151, .005, .05, -.02) for n in r7.NAMES[1:]}
        self.assertEqual(self.run_choose(over, over)["qualifying"], [])


class ReportTests(unittest.TestCase):
    def test_report_writes_every_configuration_against_r0(self):
        rng = np.random.default_rng(0)
        n = 40
        poses = np.zeros((n, 17, 3))
        poses[::2, 4:, 0] = np.arange(13)
        poses[:10, 3, 0] = -2.
        times = np.tile(np.arange(-4, 13)*.5, (n, 1))
        d = dict(T=np.arange(n), parent=np.repeat(np.array(list("abcd")), 10), poses=poses, times=times)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for s in SEEDS:
                base = {k: rng.uniform(0, 1, n) for k in r7.METRICS}
                for name in r7.NAMES:
                    vals = dict(base, overlap=base["overlap"]-(.1 if name != "R0" else 0.))
                    np.savez(tmp/f"{name}_{s}.npz", seed=s, name=name, split=DIGEST, T=d["T"], **vals)
            with patch.object(r7, "data", lambda city: d), patch.object(r7, "digest", lambda: DIGEST), patch.object(r7, "output", lambda c, n, s: tmp/f"{n}_{s}.npz"), \
                 patch.object(r7, "RESULTS", tmp), patch("builtins.print"):
                r7.report("boston")
            with (tmp/"round7_mpc_boston.csv").open(encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["seeds"] == "all_seeds" and r["metric"] == "overlap"]
        self.assertEqual([r["config"] for r in rows], list(r7.NAMES[1:]))
        self.assertTrue(all(abs(float(r["difference"])+.1) < 1e-9 for r in rows))


if __name__ == "__main__":
    unittest.main()
