import unittest

import numpy as np

from src.datasets.scene_context import MapIndex, lane_points, map_tokens
from src.datasets.v2_samples import TICKS, build, frames_at, logged_context
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import FRAMES, run_v2
from tests.test_runner_v2 import episodes
from tests.test_scene_context import LINES

FRAME_TIMES = np.r_[-2., -1.5, -1., -.5, np.arange(61)*.1]


def logged(n=4, seed=5):
    """Replay records whose egos drive straight at constant speed through all 65 frames."""
    rng = np.random.default_rng(seed)
    _, _, boxes, offsets = episodes(n, seed)
    yaw, speed = rng.uniform(-np.pi, np.pi, n), rng.uniform(1, 10, n)
    start = rng.uniform(-20, 20, (n, 2))
    poses = np.stack([np.column_stack([start[:, 0] + speed*t*np.cos(yaw), start[:, 1] + speed*t*np.sin(yaw), yaw])
                      for t in FRAME_TIMES], 1)
    return dict(poses=poses, times=np.tile(FRAME_TIMES, (n, 1)), boxes=boxes, offsets=offsets), speed


class Contexts(unittest.TestCase):
    def test_frames_match_the_runner(self):
        d, _ = logged()
        seen = {}

        class Grab:
            def plan(self, context):
                seen[context.tick] = context
                return np.zeros((len(context.state), 6, 2))

        run_v2(Grab(), Pursuit(), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        for tick, context in seen.items():
            self.assertEqual(frames_at(tick), context.frames)
        first = logged_context(d, 0)
        for field in ("state", "history", "times", "boxes", "offsets"):
            np.testing.assert_array_equal(getattr(first, field), getattr(seen[0], field), field)

    def test_later_frames_are_hidden_and_speed_is_logged(self):
        d, speed = logged()
        for tick in (5, 30):
            context = logged_context(d, tick)
            counts = np.diff(context.offsets).reshape(-1, FRAMES)
            self.assertEqual(counts[:, 4 + tick + 1:].sum(), 0)
            self.assertGreater(counts[:, :4 + tick + 1].sum(), 0)
            np.testing.assert_allclose(context.state[:, 3], speed, rtol=1e-9)
            np.testing.assert_allclose(context.history[:, -1], d["poses"][:, 4 + tick])


class Samples(unittest.TestCase):
    def test_targets_shapes_and_lane_rebuild(self):
        d, speed = logged()
        index = MapIndex.build(LINES, {1: 10, 2: 10, 3: 30, -7: -70})
        routes = [(10,), (), (30, -70), (10, 30)]
        samples = build(d, index, routes=routes, k=8, m=16)
        n = len(d["poses"])*len(TICKS)
        self.assertEqual(samples["target"].shape, (n, 6, 2))
        self.assertEqual(samples["agents"].shape, (n, 8, 5, 7))
        self.assertEqual(samples["segments"].shape, (n, 16))
        self.assertEqual(sorted(set(samples["tick"].tolist())), list(TICKS))
        expected = np.stack([speed[:, None]*.5*np.arange(1, 7), np.zeros((len(speed), 6))], -1)
        for tick in TICKS:
            np.testing.assert_allclose(samples["target"][samples["tick"] == tick], expected, atol=1e-4)
        tokens = map_tokens(logged_context(d, 30), index, routes=routes, m=16)
        rows = samples["tick"] == 30
        np.testing.assert_array_equal(lane_points(index, samples["segments"][rows].astype(np.int64),
                                                  samples["pose"][rows]), tokens.lanes)
        np.testing.assert_array_equal(samples["lane_flags"][rows], tokens.attributes)


if __name__ == "__main__":
    unittest.main()
