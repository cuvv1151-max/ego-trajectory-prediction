import unittest
from v3_reports.v38l_477 import first_change, use_k3


class InterventionTest(unittest.TestCase):
    def test_policy(self):
        for first in (0, 21, 59):
            for tick in range(60):
                self.assertFalse(use_k3("k0", tick, first))
                self.assertTrue(use_k3("k3", tick, first))
                self.assertEqual(use_k3("only", tick, first), tick == first)
                self.assertEqual(use_k3("except", tick, first), tick != first)
        with self.assertRaises(ValueError):
            use_k3("bad", 0, 0)

    def test_first(self):
        x = [[0,0,t,1] for t in range(5)]
        y = [[0,0,t,int(t < 2)] for t in range(5)]
        self.assertEqual(first_change(x,y), 2)
        with self.assertRaises(ValueError):
            first_change(x,y[:-1])
