import unittest
from unittest.mock import patch

import numpy as np

from v3_reports.v34_full_report import groups


class FullGroups(unittest.TestCase):
    def test_partition(self):
        d = dict(parent=np.arange(5))
        with patch("v3_reports.v34_full_report.cohorts",
                   return_value=dict(hold=np.array([True, True, False, False, True]))):
            g = groups(d, [1,3])
        np.testing.assert_array_equal(np.flatnonzero(g["remainder"]), [0,2,4])
        np.testing.assert_array_equal(np.flatnonzero(g["remainder_hold"]), [0,4])
        self.assertFalse(np.any(g["remainder"] & g["pilot"]))

    def test_invalid_cases(self):
        for ids in ([-1], [5], [2,2]):
            with self.assertRaises(ValueError):
                groups(dict(parent=np.arange(5)), ids)
