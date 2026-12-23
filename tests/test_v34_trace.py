import unittest


import numpy as np

from v3_reports.v34_probe import classify, interval
from v3_reports.v34_trace import subset, record


def sample_rows(*args):
    raise AssertionError("unexpected sampler")


class Stub:
    def plan(self):
        return sample_rows(None, None, None, None, [(17, 1, 5)], 16, 512)


class TraceTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual([interval(t) for t in (.1, .5, .501, 1., 6., 6.01)], [0, 0, 1, 1, 11, 11])

    def test_subset(self):
        d = dict(offsets=np.arange(196), boxes=np.arange(195), poses=np.arange(3), times=np.arange(3))
        small = subset(d, np.array([2, 0, 2]))
        np.testing.assert_array_equal(small["boxes"][::65], [130, 0, 130])
        self.assertEqual(small["offsets"][-1], 195)

    def test_original_keys(self):
        from unittest.mock import patch
        planner = Stub()
        values = np.zeros((1, 16, 6, 2))
        with patch(__name__+".sample_rows", return_value=values) as sampler:
            draws, _, _ = record(planner, [462, 657])
            planner.plan()
            self.assertEqual(sampler.call_args.args[4], [(17, 657, 5)])
            self.assertTrue(np.isnan(draws[0]).all())
            np.testing.assert_array_equal(draws[1, 1], values[0])

    def test_overlap_exclusion_and_partial_coverage(self):
        flags = np.zeros((16, 11), bool)
        flags[:13, 6] = True
        flags[13, 5] = True
        hit = np.arange(16) == 14
        r = classify(flags, hit, 0)
        self.assertEqual((r["map_only_count"], r["alternatives"], r["inside_alternatives"]),
                         (3, 2, 1))
        self.assertEqual(r["usable_ids"], "13|15")
        self.assertEqual(r["selected_inside"], 1)
        with self.assertRaises(ValueError):
            classify(flags, hit, 13)
