"""The descriptive Round 9 tables must agree with the published ones and with what docs/round9.md says."""
import unittest

import numpy as np

from round9 import describe


class Describe(unittest.TestCase):
    def test_logged_motion(self):
        times = np.r_[-2., -1.5, -1., -.5, np.arange(61)*.1]
        yaw = np.r_[np.zeros(5), np.linspace(0, .8, 60)]  # 46 degrees

        def clip(speed, heading=np.zeros(65)):
            x = np.concatenate([[0.], np.cumsum(np.diff(times)*np.broadcast_to(speed, 65)[1:])])
            return np.column_stack([x, np.zeros(65), heading])
        ramp = lambda a, b: np.r_[np.full(5, a), np.linspace(a, b, 60)]
        clips = [clip(8.), clip(ramp(5., 0.)), clip(5., yaw), clip(ramp(9., 5.)), clip(ramp(3., 8.)), clip(.3)]
        got = np.stack(list(describe.kinds(np.stack(clips), np.tile(times, (6, 1))).values()))
        np.testing.assert_array_equal(got, np.eye(5, 6, dtype=bool))

    def test_tables_agree_with_the_published_scores(self):
        drives, motion = describe.read(describe.DRIVES), describe.read(describe.MOTION)
        clips = np.array([int(r["clips"]) for r in drives])
        self.assertEqual((len(drives), clips.sum(), sum(int(r["clips"]) for r in motion)), (100, 19941, 19941))
        for r in describe.read("results/round9_systems.csv"):
            if r["cohort"] == "all" and r["metric"] in describe.METRICS:
                each = np.array([float(d[f"{r['system']}_{r['metric']}"]) for d in drives])
                self.assertAlmostEqual(float(each@clips/clips.sum()), float(r["pooled"]), 5)
        self.assertAlmostEqual(sum(float(r["share_of_total_difference"]) for r in motion), 1, 5)
        gap = sum(float(r["difference"])*int(r["clips"]) for r in motion)/clips.sum()
        published, = (r for r in describe.read("results/round9_scores.csv") if (
            r["comparison"], r["seeds"], r["cohort"], r["metric"]) == ("C2", "all_seeds", "all", "mean_error"))
        self.assertAlmostEqual(gap, float(published["difference"]), 5)

    def test_titles_of_the_figure(self):
        import matplotlib.pyplot as plt
        fig = describe.figure()
        titles = [ax.get_title(loc="left") for ax in fig.axes]
        plt.close(fig)
        self.assertEqual(titles[:2], ["C1: overlap falls with the MPC in 99 of 100 drives",
                                      "C2: error rises with diffusion in 89 of 100 drives"])


if __name__ == "__main__":
    unittest.main()
