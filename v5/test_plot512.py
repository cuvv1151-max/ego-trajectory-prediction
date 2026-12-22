"""The V5.12 summary must agree with the committed results it is drawn from."""
import unittest
from v5 import plot512


class Summary(unittest.TestCase):
    def test_decisions_follow_their_thresholds(self):
        rows = plot512.decisions()
        self.assertEqual([r['holds'] for r in rows], [True, True, True, True, False, False])
        for r in rows:
            clear = r['hi'] < r['threshold'] if r['better'] == 'below' else r['lo'] > r['threshold']
            self.assertEqual(clear, r['holds'], r['round'])

    def test_failure_counts(self):
        rows = plot512.pairs()
        self.assertEqual((len(rows), sum(r['I_fail'] for r in rows), sum(r['F_fail'] for r in rows)), (3360, 35, 20))
        self.assertEqual(sum(r['F_fail'] and r['F_e_yaw'] < plot512.STUCK_DEG for r in rows), 11)
        by = plot512.failures_by_scene(rows)
        self.assertEqual(sum(f > 0 for _, f in by.values()), 8)

    def test_threshold_matches_the_freeze(self):
        self.assertEqual(plot512.load('v59_freeze.json')['s_star'], plot512.S_STAR)


if __name__ == '__main__':
    unittest.main()
