"""The numbers of v6/report.md and of both homepages against the result tables, and the figure drawn from them."""
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
SEEDS = ('B17', 'B37', 'B73')
LIGHTS = ('night', 'day')
MEASURES = ('recall', 'precision')


def table(name):
    with (RESULTS/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def text(name):
    return (ROOT/name).read_text(encoding='utf8')


def signed(x, digits=1):
    return f'{100*x:+.{digits}f}'.replace('-', '−')


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = json.loads((RESULTS/'v6_test.json').read_bytes())
        cls.counts = Counter()
        for r in table('v6_scenes.csv'):
            for k in ('gt', 'tp', 'fp'):
                cls.counts[r['light'], r['arm'], k] += int(r[k])

    def score(self, light, arm, measure):
        if arm == 'B':
            return sum(self.score(light, s, measure) for s in SEEDS)/len(SEEDS)
        gt, tp, fp = (self.counts[light, arm, k] for k in ('gt', 'tp', 'fp'))
        return tp/gt if measure == 'recall' else tp/(tp + fp)

    def test_scores_follow_from_the_scene_counts(self):
        for light in LIGHTS:
            for measure in MEASURES:
                for arm in ('A', 'B', 'C', *SEEDS):
                    self.assertAlmostEqual(self.score(light, arm, measure), self.test[light][arm][measure]['value'], 5)

    def test_curve_agrees_at_the_chosen_thresholds(self):
        curve = {(r['light'], r['arm'], float(r['threshold'])): r for r in table('v6_curve.csv')}
        for arm, threshold in self.test['thresholds'].items():
            for light in LIGHTS:
                for k in ('gt', 'tp', 'fp'):
                    self.assertEqual(int(curve[light, arm, threshold][k]), self.counts[light, arm, k])

    def test_decisions(self):
        report = text('v6/report.md')
        for name, d in self.test['decisions'].items():
            change = self.score(d['light'], 'B', d['measure']) - self.score(d['light'], 'A', d['measure'])
            self.assertAlmostEqual(change, d['value'], 4)
            self.assertEqual(d['holds'], d['low'] > d['limit'])
            row = next(line for line in report.splitlines() if line.startswith((f'| {name} ', f'| **{name} ')))
            for x in (d['value'], d['low'], d['high']):
                self.assertIn(signed(x, 2), row)
            self.assertIn('**不成立**' if not d['holds'] else '| 成立 |', row)

    def test_score_table(self):
        rows = [line for line in text('v6/report.md').splitlines() if line.startswith('| ') and line.count('%') == 4]
        self.assertEqual(len(rows), 3)
        for arm, row in zip('ABC', rows):
            cells = [c.strip(' *') for c in row.split('|')][1:]
            self.assertTrue(cells[0].startswith(arm))
            self.assertEqual(float(cells[1]), self.test['thresholds']['B17' if arm == 'B' else arm])
            cells = cells[2:6]
            wanted = [f'{100*self.score(light, arm, m):.1f}%' for light in LIGHTS for m in MEASURES]
            self.assertEqual(cells, wanted)

    def test_homepages(self):
        d = self.test['decisions']['N']
        change = [signed(d[k]) for k in ('value', 'low', 'high')]
        before, after = (f'{100*self.score("night", arm, "recall"):.1f}%' for arm in 'AB')
        for name in ('README.md', 'docs/README.zh-CN.md', 'CHANGELOG.md'):
            page = text(name)
            for x in (*change, before, after):
                self.assertIn(x, page, name)

    def test_figure(self):
        from v6.plot import draw
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'figure.png'
            draw(RESULTS, path)
            self.assertGreater(path.stat().st_size, 20000)


if __name__ == '__main__':
    unittest.main()
