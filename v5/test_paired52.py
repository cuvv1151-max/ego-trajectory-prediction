import unittest

from v5.paired52 import ARMS, ATE, METRICS, ROT, TRANS, SCENES, decide


class PairedSelection(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(scene=s,arm=a,**dict.fromkeys(METRICS,1.)) for s in SCENES for a in ARMS]
        self.wide=[r for r in self.rows if r['arm']=='wide']
        for r in self.wide[:3]:
            r[ATE]=.8

    def test_three_wins(self):
        self.assertEqual(decide(self.rows)['selected'],'wide')
        self.wide[2][ATE]=1.
        self.assertEqual(decide(self.rows)['selected'],'base')

    def test_average_must_improve(self):
        self.wide[-1][ATE]=2.
        self.assertEqual(decide(self.rows)['selected'],'base')

    def test_reject_higher_relative_error(self):
        for k in (TRANS,ROT):
            self.wide[0][k]=1.01
            self.assertEqual(decide(self.rows)['selected'],'base')
            self.wide[0][k]=1.

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            decide(self.rows[:-1])
        with self.assertRaises(ValueError):
            decide(self.rows+[self.rows[0]])
