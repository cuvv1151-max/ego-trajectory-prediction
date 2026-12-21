import unittest
from v4.report44 import presence,status,majority


class ReportTest(unittest.TestCase):
    def test_presence(self):
        self.assertEqual(presence([], 'vehicle'),'not_seen')
        self.assertEqual(presence([dict(category='truck')],'vehicle'),'visible')
        self.assertEqual(presence([dict(category='person')],'vehicle'),'not_seen')
        self.assertEqual(presence([dict(category='person')],'pedestrian'),'visible')

    def test_abstention(self):
        self.assertEqual(status('visible','uncertain'),'abstain')
        self.assertEqual(status('uncertain','visible'),'unknown')
        self.assertEqual(status('visible','not_seen'),'FN')
        self.assertEqual(status('not_seen','visible'),'FP')

    def test_majority(self):
        self.assertEqual(majority([dict(human=s) for s in ['visible','not_seen','not_seen','uncertain']]),2)
