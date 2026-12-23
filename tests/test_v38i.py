import unittest
from unittest.mock import patch

import numpy as np

from v3_reports import v38i_full as run


class FullMapTests(unittest.TestCase):
    def test_arm_isolation_and_cv(self):
        def probe(draws, area, arm, changes, timestamps):
            return arm, penalties(draws, timestamps, area, None, "M1")

        class Maps:
            def costs(self, plans, pose, arms):
                return {name: name for name in arms}

        score = run.scorer(Maps())
        with patch.object(run.f, "score", probe):
            for arm in ("MAP3", "MAP4"):
                self.assertEqual(score(None, None, arm, None, None), ("cv", arm))
            with self.assertRaises(ValueError):
                score(None, None, "MAP0", None, None)

    def test_inactive_rows_unchanged(self):
        draws = np.full((2, 12, 16, 6, 2), np.nan)
        local = np.ones((2, 6, 2))
        for arm in run.ARMS:
            observe = run.scorer(None)(draws, None, arm, None, None)
            np.testing.assert_array_equal(observe(None, None, local.copy(), 0), local)

    def test_unpaired_rejected(self):
        base = np.zeros((len(run.full.KEYS), 3, 5))
        with self.assertRaises(ValueError):
            list(run.report.summarize("boston", np.arange(5), {}, base,
                                      {"MAP3": base[:, :2]}))
