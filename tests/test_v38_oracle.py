import unittest
import numpy as np
from v3_reports.v38_oracle import eligible, evaluate, select


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.d = np.zeros((1,16,6,2), np.float32)
        self.target = np.zeros((1,6,2))
        self.zero = np.zeros((1,16))
        self.w = np.ones((1,1))
        self.picks = dict(m2=np.array([0]))

    def test_ties(self):
        p = select(self.d, self.zero, self.zero, self.w, self.w)
        self.assertTrue(all(x.item() == 0 for x in p.values()))
        p["m2"][0] = 4
        vals, _ = evaluate(self.d, self.target, p)
        self.assertEqual(vals["m2_best"][0], 1)

    def test_oracle_uses_one_complete_path(self):
        self.d[:, :, -1, 0] = 3.
        self.d[:, 1, :, 0] = 1.
        vals, oracle = evaluate(self.d, self.target, self.picks)
        self.assertEqual(oracle[0], 0)
        self.assertEqual(vals["oracle_ade"][0], .5)
        self.assertEqual(vals["oracle_fde"][0], 3)
        self.assertEqual(vals["min_fde"][0], 1)
        self.assertEqual(vals["all_miss"][0], 0)
        self.assertEqual(vals["m2_miss"][0], 1)

    def test_cost_constraint(self):
        self.d[:, :, :, 0] = 2.
        self.d[:, 1:3] = 0.
        a, b = self.zero.copy(), self.zero.copy()
        a[0,1], b[0,2] = 1., 1.
        mask = eligible(a,b,self.picks["m2"])
        v, _ = evaluate(self.d, self.target, self.picks, mask)
        self.assertEqual(v["restricted_gap"][0], 0)
        self.assertEqual(v["gap"][0], 2)
        self.assertEqual(v["m2_miss"][0], 0)

    def test_reject_nan_and_invalid_mask(self):
        with self.assertRaises(ValueError):
            evaluate(self.d, self.target, self.picks, self.zero.astype(bool))
        self.d[0,1,0,0] = np.nan
        with self.assertRaises(ValueError):
            select(self.d, self.zero, self.zero, self.w, self.w)
