import unittest

import numpy as np

from src.datasets.scene_context import SIGNAL_FRAMES, Lights, MapIndex, map_tokens
from src.simulation.executor import Pursuit
from src.simulation.runner_v2 import FRAMES, run_v2


def contexts(pose=(0., 0., np.pi/2), speed=0.):
    """Every planning context of one clip whose ego starts at pose, with no vehicles."""
    x, y, yaw = pose
    ts = np.array([[-2., -1.5, -1., -.5, 0.]])
    warm = np.array([[[x + speed*t*np.cos(yaw), y + speed*t*np.sin(yaw), yaw] for t in ts[0]]])
    seen = []

    class Grab:
        def plan(self, context):
            seen.append(context)
            return np.zeros((1, 6, 2))

    run_v2(Grab(), Pursuit(), warm, ts, np.zeros((0, 6)), np.zeros(FRAMES + 1, int))
    return seen


# Lane 1 runs north along x = 0 from y = 0 to y = 50. Connector 7 (key -7) continues it to
# y = 60. Lane 2 lies 200 m away. Lane 3 runs east along y = 30.
LINES = {1: np.array([[0., 0.], [0., 50.]]), -7: np.array([[0., 50.], [0., 60.]]),
         2: np.array([[200., 0.], [200., 30.]]), 3: np.array([[-20., 30.], [20., 30.]])}


class Index(unittest.TestCase):
    def test_segments(self):
        index = MapIndex.build(LINES)
        lane1 = index.points[index.key == 1]
        self.assertEqual(lane1.shape, (3, 10, 2))  # 50 m gives 20, 20 and 10 m pieces
        np.testing.assert_allclose(lane1[0, 0], [0, 0])
        np.testing.assert_allclose(lane1[-1, -1], [0, 50])
        np.testing.assert_allclose(index.heading[index.key == 1], np.pi/2)
        np.testing.assert_allclose(index.heading[index.key == 3], 0, atol=1e-5)

    def test_repeated_points_are_dropped(self):
        index = MapIndex.build({5: np.array([[0., 0.], [0., 0.], [10., 0.]])})
        self.assertEqual(index.points.shape, (1, 10, 2))


class Tokens(unittest.TestCase):
    def test_ego_frame_radius_and_order(self):
        # The ego stands at (0, 10) facing north, so lane 1 runs straight ahead along +x.
        tokens = map_tokens(contexts((0., 10., np.pi/2))[0], MapIndex.build(LINES), m=16)
        keys = tokens.keys[0][tokens.mask[0]]
        self.assertNotIn(2, keys)  # 200 m away
        self.assertEqual(keys[0], 1)  # the segment under the ego comes first
        first = tokens.lanes[0, 0]
        np.testing.assert_allclose(first[:, 1], 0, atol=1e-5)  # on the ego's line
        np.testing.assert_allclose(first[:, 2:], np.tile([1, 0], (10, 1)), atol=1e-5)  # same heading
        np.testing.assert_allclose(sorted(first[:, 0])[0], -10, atol=1e-5)  # starts 10 m behind
        connector = keys.tolist().index(-7)
        self.assertEqual(tokens.attributes[0, connector, 0], 1)

    def test_slot_cap(self):
        tokens = map_tokens(contexts((0., 10., np.pi/2))[0], MapIndex.build(LINES), m=2)
        self.assertEqual(tokens.mask.sum(), 2)

    def test_lights_at_the_current_frame_only(self):
        index = MapIndex.build(LINES)
        seen = contexts((0., 10., np.pi/2))
        # Connector 7 is red at frame 4 (tick 0) and green at frame 9 (tick 5).
        h4, h9 = SIGNAL_FRAMES.index(4), SIGNAL_FRAMES.index(9)
        lights = Lights([0, 0], [h4, h9], [7, 7], ["red", "green"])

        def colour(context):
            tokens = map_tokens(context, index, lights, m=16)
            s = tokens.keys[0].tolist().index(-7)
            return tokens.attributes[0, s, 1:3].tolist()

        self.assertEqual(colour(seen[0]), [1, 0])
        self.assertEqual(colour(seen[1]), [0, 1])
        self.assertEqual(colour(seen[2]), [0, 0])
        # A report for a later frame never changes an earlier context.
        later = Lights([0, 0, 0], [h4, h9, SIGNAL_FRAMES.index(14)], [7, 7, 7], ["red", "green", "red"])
        self.assertEqual(map_tokens(seen[0], index, later, m=16).attributes.tolist(),
                         map_tokens(seen[0], index, lights, m=16).attributes.tolist())

    def test_conflicting_reports_count_as_unknown(self):
        lights = Lights([0, 0], [4, 4], [7, 7], ["red", "green"])
        self.assertEqual(lights.at(0, 4, 7), 0)
        self.assertEqual(Lights([0], [4], [7], ["yellow"]).at(0, 4, 7), 0)

    def test_no_lanes_nearby(self):
        tokens = map_tokens(contexts((1000., 1000., 0.))[0], MapIndex.build(LINES), m=4)
        self.assertFalse(tokens.mask.any())


if __name__ == "__main__":
    unittest.main()
