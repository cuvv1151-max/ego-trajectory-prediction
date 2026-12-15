import tempfile
import unittest
from pathlib import Path

from experiments import plot_rounds


class Rounds(unittest.TestCase):
    def test_primary_outcomes_come_from_the_result_tables(self):
        got = {label.split(" · ")[0]: (round(est, 3), round(lo, 3), round(hi, 3), verdict)
               for _, label, est, lo, hi, verdict in plot_rounds.estimates()}
        self.assertEqual(got["6a"], (6.349, 1.515, 12.5, "Confirmed"))
        self.assertEqual(got["6b"], (18.452, 10.909, 27.011, "Confirmed"))
        self.assertEqual(got["6.5"], (-0.248, -0.264, -0.232, "Confirmed"))
        self.assertEqual(got["7 C2"], (-0.002, -0.012, 0.007, "Not confirmed"))
        self.assertEqual(got["8 C1"], (-1.816, -2.103, -1.536, "Confirmed"))
        self.assertEqual(got["8 C3"][:3], (-0.145, -0.19, -0.1))

    def test_figure_is_written(self):
        with tempfile.TemporaryDirectory() as d:
            out = plot_rounds.main(Path(d)/"rounds.png")
            self.assertGreater(out.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
