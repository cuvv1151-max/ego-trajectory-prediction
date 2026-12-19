import unittest
import numpy as np
from v3_reports.v35_analysis import extremes, partition, transitions


class AttributionTests(unittest.TestCase):
    def test_flips_are_paired(self):
        d = np.array([[1, -1, 0], [1, 0, -1], [-1, 1, -1]])
        self.assertEqual(transitions(d), [4, 3, 1, 1])

    def test_pilot_and_boundaries(self):
        poses = np.zeros((6, 6, 3))
        poses[:, 3, 0] = [0, 0, 0, .1, .5, .5]
        poses[:, 5, 0] = [.5, 1, 2, 2, 3, 3]
        data = dict(poses=poses, times=-np.ones((6, 6)), parent=np.arange(6))
        masks = partition(data, [5])
        for i, name in enumerate(("hold", "creep", "near", "rolling", "moving", "pilot")):
            np.testing.assert_array_equal(np.flatnonzero(masks[name]), [i])

    def test_examples_exclude_pilot_and_duplicate_drives(self):
        d = np.tile([-10., -2., -1., 3.], (3, 1))
        rows = list(extremes("boston", dict(parent=[0, 1, 1, 2]),
                             [False, True, True, True],
                             dict(mean_error=d, overlap=d*0, off_map=d*0)))
        self.assertEqual([row[2] for row in rows], [1, 3])
