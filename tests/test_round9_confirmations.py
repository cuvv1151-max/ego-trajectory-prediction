"""The forest plot of every planning confirmation must show the registered outcomes of round 9 and all earlier rows."""
import csv
import tempfile
import unittest
from pathlib import Path

from experiments import plot_rounds
from round9 import confirmations


class Confirmations(unittest.TestCase):
    def test_rows(self):
        shown = [row for _, _, items in confirmations.estimates() for row in items]
        earlier = [row for row in shown if not row[1].startswith("9 ")]
        self.assertEqual([row[2:] for row in earlier], [row[2:] for row in plot_rounds.estimates()])
        new = {row[1].split(" ·")[0]: row[2:] for row in shown if row[1].startswith("9 ")}
        self.assertEqual({k: v[-1] for k, v in new.items()}, {"9 C1": "Confirmed", "9 C2": "Not confirmed"})
        with (plot_rounds.ROOT/"results/round9_decision.csv").open(encoding="utf-8") as f:
            primary = [r for r in csv.DictReader(f) if r["criterion"] == "primary"]
        upper = {f"9 {r['comparison']}": float(r["value"]) for r in primary}
        self.assertAlmostEqual(new["9 C1"][2], 100*upper["9 C1"], 9)
        self.assertAlmostEqual(new["9 C2"][2], upper["9 C2"], 9)

    def test_figure(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertGreater(confirmations.main(Path(folder)/"confirmations.png").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
