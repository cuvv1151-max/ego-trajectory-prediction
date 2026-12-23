"""The odometry figure must agree with the committed test results it is drawn from."""
import unittest
from v5 import plot514


class Odometry(unittest.TestCase):
    def test_counts_and_verdicts(self):
        rows = {(r['test'], r['arm']): r for r in plot514.comparisons()}
        self.assertEqual({k: r['counts'] for k, r in rows.items()},
                         {('v513', 'P'): [29, 35], ('v513', 'S'): [29, 6], ('v514', 'S'): [16, 7], ('v514', 'K'): [16, 5],
                          ('v514', 'V'): [16, 3]})
        self.assertEqual({k: r['verdict'] for k, r in rows.items()},
                         {('v513', 'P'): 'no evidence', ('v513', 'S'): 'no evidence', ('v514', 'S'): 'described only',
                          ('v514', 'K'): 'holds', ('v514', 'V'): 'holds'})
        for (test, _), r in rows.items():
            self.assertEqual(r['hi'] < 0, test == 'v514', 'the title of the left panel')

    def test_scene_changes_add_up(self):
        for name, arm in (('v513', 'S'), ('v514', 'K')):
            net, (before, after) = plot514.failures(name, arm)
            self.assertEqual(sum(net.values()), after - before)
        two = sorted(plot514.failures('v513', 'S')[0].values())[:2]
        self.assertGreater(2 * sum(-v for v in two), 29 - 6, 'the title of the right panel')
        self.assertEqual(min(plot514.failures('v514', 'K')[0].values()), -2)


if __name__ == '__main__':
    unittest.main()
