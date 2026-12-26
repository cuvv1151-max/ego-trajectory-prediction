"""The numbers of v7/report.md and of both homepages against the result tables, and the figure drawn from them."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from v7.describe import DRIVES, MODES, ROOT, Drives, read

SCORES = {(r["comparison"], r["seeds"], r["cohort"], r["metric"]): r for r in read("results/v7_scores.csv")}
LEVELS = {(r["mode"], r["system"], r["cohort"], r["metric"]): float(r["pooled"]) for r in read("results/v7_systems.csv")}
DECISION = {(r["claim"], r["criterion"]): r for r in read("results/v7_decision.csv")}


def text(name):
    return (ROOT/name).read_text(encoding="utf-8").replace("**", "")


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−")


def span(values, scale=100, digits=2, word="到", brackets="（）"):
    a, b, c = (signed(scale*v, digits) for v in values)
    return a, f"{brackets[0]}{b} {word} {c}{brackets[1]}"


def score(comparison, cohort="all", metric="overlap", seeds="all_seeds"):
    r = SCORES[comparison, seeds, cohort, metric]
    return tuple(float(r[k]) for k in ("difference", "low", "high"))


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drives, cls.report = Drives(), text("v7/report.md")

    def row(self, start):
        """The cells of the report's one table row that starts like this."""
        lines = [x for x in self.report.splitlines() if x.startswith(f"| {start}")]
        self.assertEqual(len(lines), 1, start)
        return [c.strip() for c in lines[0].strip("|").split("|")]

    def test_drives_agree_with_the_published_tables(self):
        self.assertEqual(len(read(DRIVES)), 50*sum(map(len, MODES.values())))
        self.assertEqual(int(self.drives.clips.sum()), 10763)
        for mode, systems in MODES.items():
            for system in systems:
                for metric in ("overlap", "contact_ahead", "contact_other"):
                    value = self.drives.interval((1, mode, system, metric))[0]
                    self.assertAlmostEqual(value, LEVELS[mode, system, "all", metric], 5)

    def test_verdicts_follow_from_the_drives(self):
        d = self.drives
        c1, before, after = (d.minus(*x) for x in (("reacting", "R1", "R0"), ("recorded", "P", "R1"), ("reacting", "P", "R1")))
        c3 = d.interval((1, "recorded", "R1", "overlap"), (-2, "reacting", "R1", "overlap"))
        for key, value in ((("C1", "primary"), c1[2]), (("C2", "recorded"), before[2]), (("C2", "reacting"), after[1]),
                           (("C3", "primary"), c3[1])):
            self.assertAlmostEqual(value, float(DECISION[key]["value"]), 5)
        self.assertTrue(c1[2] < 0 and before[2] < 0 < after[1] and c3[1] > 0)
        self.assertEqual({r["passed"] for r in DECISION.values()}, {"True", "confirmed"})

    def test_decision_table(self):
        c3 = self.drives.interval((1, "recorded", "R1", "overlap"), (-2, "reacting", "R1", "overlap"))
        rows = {"C1 反应车里": score("reacting: R1 - R0"), "G1": score("reacting: R1 - R0", "hold", "reaches_2m"),
                "G2": score("reacting: R1 - R0", metric="off_map"), "G3": score("reacting: R1 - R0", metric="mean_error"),
                "G4": score("reacting: R1 - R0", "near", "reaches_2m"), "C2 录像车里": score("recorded: P - R1"),
                "C2 反应车里": score("reacting: P - R1"), "C3 ": c3}
        for start, values in rows.items():
            a, b = span(values, 1, 3) if start == "G3" else span(values)
            cells = self.row(start)
            self.assertEqual(cells[3], f"{a} {'米' if start == 'G3' else '个百分点'}{b}")
            self.assertEqual(cells[4], "成立")

    def test_overlap_and_driver_tables(self):
        level = lambda mode, s: f"{100*LEVELS[mode, s, 'all', 'overlap']:.2f}" if s in MODES[mode] else "没跑"
        names = dict(recorded="录像车", reacting="反应车", careless="反应车，粗心", slow="反应车，迟钝")
        lines = [[c.strip() for c in x.strip("|").split("|")] for x in self.report.splitlines() if x.startswith("| ")]
        for mode, name in names.items():
            self.assertIn([name, *(level(mode, s) for s in ("R0", "R1", "G", "P"))], lines)
            self.assertIn([name, *("".join(span(score(f"{mode}: {pair}"))) for pair in ("R1 - R0", "P - R1"))], lines)

    def test_other_measures(self):
        share = lambda c, m: [f"{100*LEVELS['reacting', s, c, m]:.2f}%" for s in ("R0", "R1", "G", "P")]
        plain = lambda c, m, n: [f"{LEVELS['reacting', s, c, m]:.{n}f}" for s in ("R0", "R1", "G", "P")]
        for start, wanted in (("先碰到前方", share("all", "contact_ahead")), ("先碰到侧后方", share("all", "contact_other")),
                              ("驶出地图", share("all", "off_map")), ("停车片段的误出发", share("hold", "reaches_2m")),
                              ("接近静止的起步，", share("near", "reaches_2m")), ("平均误差（米）", plain("all", "mean_error", 3)),
                              ("沿录像路线前进", plain("all", "progress", 2)), ("加加速度", plain("all", "jerk_rms", 3))):
            self.assertEqual(self.row(start)[1:], wanted)

    def test_what_the_other_vehicles_pay(self):
        for start, metric in (("有车刹到", "hard_braking"), ("发生重叠，或者", "overlap_or_hard_braking")):
            wanted = [f"{100*self.drives.interval((1, 'reacting', s, metric))[0]:.2f}" for s in ("R0", "R1", "G", "P")]
            self.assertEqual(self.row(start)[1:], wanted)
        run = json.loads((ROOT/"results/v7_run.json").read_bytes())["other_vehicles"]
        for metric, key in (("hard_braking", "clips_braking_over_4"),):
            for s in ("R0", "R1", "G"):
                seeds = [run[f"reacting {s} {k}"][key] for k in (17, 37, 73)]
                self.assertAlmostEqual(self.drives.interval((1, "reacting", s, metric))[0], sum(seeds)/3, 5)
        for (b, a), words in ((("R1", "R0"), "R1 比 R0 少 "), (("P", "R1"), "P 比 R1 多 ")):
            value, interval = span(self.drives.minus("reacting", b, a, "overlap_or_hard_braking"))
            self.assertIn(f"{words}{value[1:]} 个百分点{interval}", self.report)

    def test_homepages(self):
        c1, before, after = score("reacting: R1 - R0"), score("recorded: P - R1"), score("reacting: P - R1")
        for name, unit, word, brackets in (("README.md", " pp ", "to", "()"), ("CHANGELOG.md", " pp ", "to", "()"),
                                           ("docs/README.zh-CN.md", " 个百分点", "到", "（）")):
            page = text(name)
            for values in (c1, before, after):
                a, b = span(values, word=word, brackets=brackets)
                self.assertIn(f"{a}{unit}{b}", page, name)
        for name in ("README.md", "docs/README.zh-CN.md"):
            for mode, system in (("reacting", "R0"), ("reacting", "R1"), ("recorded", "R1")):
                self.assertIn(f"{100*LEVELS[mode, system, 'all', 'overlap']:.2f}%", text(name), name)

    def test_drives_better_and_worse(self):
        r = SCORES["reacting: R1 - R0", "all_seeds", "all", "overlap"]
        self.assertEqual([r[k] for k in ("drives_lower", "drives_tied", "drives_higher")], ["48", "2", "0"])
        self.assertIn("48 段更低，2 段持平，没有一段更高", self.report)

    def test_figure(self):
        from v7.describe import figure
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"figure.png"
            figure().savefig(path, dpi=80)
            self.assertGreater(path.stat().st_size, 20000)


if __name__ == "__main__":
    unittest.main()
