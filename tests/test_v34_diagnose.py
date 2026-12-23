import unittest

import numpy as np

from v3_reports.v34_diagnose import summarize, turn_mask


class TestOffMap(unittest.TestCase):
    def test_crossing_pi_is_not_turn(self):
        poses = np.zeros((3, 2, 3))
        poses[:, :, 2] = np.deg2rad([[179, -179], [0, 31], [0, -45]])
        np.testing.assert_array_equal(turn_mask(poses), [False, True, True])

    def test_seed_pairing_and_drive_removal(self):
        a = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1]], bool)
        b = np.array([[1, 1, 0], [0, 1, 0], [1, 1, 0]], bool)
        row = summarize(a, b, np.array([1, 1, 2]))
        self.assertEqual((row["added"], row["removed"], row["repeat_added"]), (3, 2, 1))
        self.assertAlmostEqual(row["delta"], 1/9)
        self.assertAlmostEqual(row["leave_one_out_min"], -1/3)
        self.assertAlmostEqual(row["leave_one_out_max"], 1/3)
        self.assertIsNone(summarize(a, b, np.ones(3))["leave_one_out_min"])
