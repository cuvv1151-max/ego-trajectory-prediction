import unittest

import numpy as np

from experiments.v2_latency import Shifted, measure, one, summary
from src.datasets.scene_context import Lights
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import run_v2, visible
from tests.test_v2_samples import logged


class Clips(unittest.TestCase):
    def test_one_clip_replays_as_inside_its_set(self):
        d, _ = logged(n=4, seed=3)
        for i in range(4):
            single = one(d, i)
            for frame in (0, 4, 30, 64):
                full_boxes, full_offsets = visible(d["boxes"], d["offsets"], frame)
                a, b = full_offsets[i*65], full_offsets[(i + 1)*65]
                boxes, offsets = visible(single["boxes"], single["offsets"], frame)
                np.testing.assert_array_equal(boxes, full_boxes[a:b])
                np.testing.assert_array_equal(offsets, full_offsets[i*65:(i + 1)*65 + 1] - a)

        class Stay:
            def plan(self, context):
                return np.zeros((len(context.state), 6, 2))
        whole = run_v2(Stay(), Pursuit(), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        single = one(d, 2)
        alone = run_v2(Stay(), Pursuit(), single["poses"][:, :5], single["times"][:, :5], single["boxes"], single["offsets"])
        np.testing.assert_allclose(alone[0], whole[2])

    def test_lights_are_read_for_the_clip(self):
        lights = Lights([2, 2, 0], [4, 4, 4], [7, 8, 7], ["red", "green", "green"])
        shifted = Shifted(lights, 2)
        self.assertEqual([shifted.at(0, 4, 7), shifted.at(0, 4, 8), Shifted(lights, 0).at(0, 4, 7)], [1, 2, 2])


class Timing(unittest.TestCase):
    def test_every_call_after_the_warm_up_is_timed(self):
        d, _ = logged(n=5, seed=4)

        class Stay:
            seconds_model = 0.

            def plan(self, context):
                Stay.seconds_model += .001
                return np.zeros((len(context.state), 6, 2))
        calls = measure(d, [0, 1, 2, 3, 4], {"A": lambda i, single: Stay()}, lambda single: Pursuit(), warmup=2)
        self.assertEqual(len(calls["A"]), 3*12)
        self.assertTrue(all(c["total"] >= 0 and abs(c["seconds_model"] - .001) < 1e-9 for c in calls["A"]))
        stats = summary([c["total"] for c in calls["A"]])
        self.assertEqual(stats["calls"], 36)
        self.assertLessEqual(stats["median"], stats["p99"])


if __name__ == "__main__":
    unittest.main()
