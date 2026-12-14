import contextlib
import io
import unittest

import numpy as np

from experiments import round6_analysis


class AnalysisTests(unittest.TestCase):
    def test_cohorts_follow_the_round_5_definitions(self):
        n = 4
        times = np.tile(np.r_[[-2, -1.5, -1, -.5], np.arange(61)*.1], (n, 1))
        speed = np.array([0., .05, .3, 2.])
        peak = np.array([3., .2, 3., 10.])
        x = np.zeros((n, 65))
        x[:, :4] = speed[:, None]*times[:, :4]
        x[:, 4:] = peak[:, None]*np.linspace(0, 1, 61)
        d = dict(poses=np.stack([x, np.zeros_like(x), np.zeros_like(x)], 2), times=times)
        g = round6_analysis.cohorts(d)
        np.testing.assert_allclose(g["speed"], speed)
        np.testing.assert_array_equal(g["near"], [True, False, False, False])
        np.testing.assert_array_equal(g["hold"], [False, True, False, False])
        np.testing.assert_array_equal(g["moving"], [False, False, False, True])

    def test_development_table_reads_tracked_results(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            round6_analysis.development()
        text = out.getvalue()
        self.assertIn("seed 17: open-loop ADE 0.611 m | replay mean 2.343 m", text)


if __name__ == "__main__":
    unittest.main()
