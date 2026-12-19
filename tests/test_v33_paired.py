import unittest
from unittest.mock import patch

import numpy as np

from v3_reports.v33_paired import JOBS, compare


class TestPaired(unittest.TestCase):
    def test_pair_sign_and_drive_counts(self):
        data = {"parent": np.array(["a", "a", "b"])}
        runs = {(mode, seed): {"mean_error": np.array([1., 2., 3.]) + seed +
                               {"flat": 0, "mean": 1, "attention": -2}[mode]}
                for mode, seed in JOBS}
        with patch("v3_reports.v33_paired.cohorts", return_value={"all": np.ones(3, bool)}), \
             patch("v3_reports.v33_paired.ROWS", (("all", "mean_error"),)):
            rows = [r for r in compare("boston", data, runs) if r[3] == "all_seeds"]
        self.assertEqual([r[6:8] for r in rows], [[3, 2]] * 3)
        np.testing.assert_allclose([r[10] for r in rows], [1., -2., -3.])
        self.assertEqual(rows[1][-3:], [2, 0, 0])
