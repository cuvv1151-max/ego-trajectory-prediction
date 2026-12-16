import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from src.datasets.route import consistent, match_lanes, read_groups, route_ahead
from src.datasets.scene_context import MapIndex, map_tokens
from tests.test_scene_context import contexts

ARC = np.array([[10 + 10*np.cos(t), 50 + 10*np.sin(t)] for t in np.linspace(np.pi, np.pi/2, 12)])
# Two parallel northbound lanes 1 and 2 form roadblock 10. From the end of lane 1, connector 7
# (roadblock -70) goes straight on to lane 4 (roadblock 40), and connector 8 (roadblock -80)
# turns right onto lane 5 (roadblock 50). Lane 3 (roadblock 30) crosses eastbound at y = 30.
LINES = {1: np.array([[0., 0.], [0., 50.]]), 2: np.array([[3.5, 0.], [3.5, 50.]]),
         -7: np.array([[0., 50.], [0., 60.]]), 4: np.array([[0., 60.], [0., 300.]]),
         -8: ARC, 5: np.array([[10., 60.], [300., 60.]]), 3: np.array([[-20., 30.], [20., 30.]])}
GRAPH = {1: [-7, -8], 2: [], -7: [4], -8: [5], 4: [], 5: [], 3: []}
GROUPS = {1: 10, 2: 10, -7: -70, 4: 40, -8: -80, 5: 50, 3: 30}
INDEX = MapIndex.build(LINES, GROUPS)


def north(y0, y1, x=0., step=.5):
    y = np.arange(y0, y1 + 1e-9, step)
    return np.column_stack([np.full(len(y), x), y, np.full(len(y), np.pi/2)])


def turn():
    """North on lane 1, along connector 8, then east on lane 5."""
    angles = np.linspace(np.pi, np.pi/2, 40)
    arc = np.column_stack([10 + 10*np.cos(angles), 50 + 10*np.sin(angles), angles - np.pi/2])
    east = np.column_stack([np.arange(10.5, 300, .5), np.full(579, 60.), np.zeros(579)])
    return np.vstack([north(5, 49.5), arc, east])


def route(poses, distance=200.):
    return route_ahead(poses, INDEX, GROUPS, LINES, GRAPH, distance)


class Groups(unittest.TestCase):
    def test_read_groups(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"map.gpkg"
            with closing(sqlite3.connect(path)) as db:
                db.execute("create table lanes_polygons (lane_fid int, lane_group_fid int)")
                db.execute("create table lane_connectors (fid int, lane_group_connector_fid int)")
                db.executemany("insert into lanes_polygons values (?, ?)", [(1, 10), (2, 10)])
                db.executemany("insert into lane_connectors values (?, ?)", [(7, 70), (9, None)])
                db.commit()
            self.assertEqual(read_groups(path), {1: 10, 2: 10, -7: -70})


class Matching(unittest.TestCase):
    def test_heading_and_reach(self):
        poses = np.array([[1., 10., np.pi/2], [3., 10., np.pi/2], [.2, 30., np.pi/2], [.2, 30., 0.],
                          [100., 100., 0.]])
        self.assertEqual(match_lanes(poses, INDEX).tolist(), [1, 2, 1, 3, 0])

    def test_fork_mismatch_is_dropped(self):
        self.assertEqual(consistent([1, 1, -7, -8, 5], GRAPH), [1, -8, 5])
        self.assertEqual(consistent([1, 2, 2], GRAPH), [1, 2])  # a lane change is kept


class Routes(unittest.TestCase):
    def test_straight_with_a_lane_change(self):
        poses = np.vstack([north(5, 20, x=0.), north(20.5, 40, x=3.5), north(40.5, 49.5, x=0.), north(50, 205)])
        roadblocks, covered = route(poses)
        self.assertEqual(roadblocks, (10, -70, 40))
        self.assertAlmostEqual(covered, 200., delta=2.)

    def test_right_turn(self):
        roadblocks, covered = route(turn())
        self.assertEqual(roadblocks, (10, -80, 50))
        self.assertAlmostEqual(covered, 200., delta=1.)

    def test_log_ends_early_and_the_graph_continues(self):
        roadblocks, covered = route(north(5, 30))
        self.assertEqual(roadblocks, (10, -70, 40))
        self.assertAlmostEqual(covered, 25.)

    def test_holding_first_does_not_change_the_route(self):
        """The route depends on where the drive goes, not on when it starts moving."""
        held = np.vstack([np.tile([0., 5., np.pi/2], (120, 1)), turn()])
        self.assertEqual(route(held)[0], route(turn())[0])


class OnRoute(unittest.TestCase):
    def test_flag_marks_the_whole_roadblock(self):
        context = contexts((1.5, 20., np.pi/2))[0]
        with_route = map_tokens(context, INDEX, routes=[(10, -80, 50)], m=32)
        keys = with_route.keys[0][with_route.mask[0]]
        flag = with_route.attributes[0][with_route.mask[0], 3]
        on = {int(k) for k, f in zip(keys, flag) if f}
        self.assertTrue({1, 2, -8}.issubset(on))
        self.assertFalse({3, -7}.intersection(on))
        without = map_tokens(context, INDEX, m=32)
        self.assertFalse(without.attributes[..., 3].any())


if __name__ == "__main__":
    unittest.main()
