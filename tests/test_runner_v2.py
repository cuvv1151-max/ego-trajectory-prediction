import hashlib
import unittest

import numpy as np

from src.datasets.scene_context import scene_tokens
from src.simulation.executor import Pursuit, run_with
from src.simulation.runner_v2 import FRAMES, V1Policy, run_v2, visible


def episodes(n=4, seed=0):
    """Synthetic clips in the replay layout: warm poses, times, and vehicle rows per frame."""
    rng = np.random.default_rng(seed)
    ts = np.tile([-2., -1.5, -1., -.5, 0.], (n, 1))
    yaw = rng.uniform(-np.pi, np.pi, n)
    speed = rng.uniform(0, 8, n)
    start = rng.uniform(-50, 50, (n, 2))
    warm = np.zeros((n, 5, 3))
    for h, t in enumerate(ts[0]):
        warm[:, h, 0] = start[:, 0] + speed*t*np.cos(yaw)
        warm[:, h, 1] = start[:, 1] + speed*t*np.sin(yaw)
        warm[:, h, 2] = yaw
    frame_time = np.r_[ts[0, :4], np.arange(61)*.1]
    rows, counts = [], []
    for i in range(n):
        cars = rng.uniform(-30, 30, (6, 2)) + start[i]
        velocity = rng.uniform(-5, 5, (6, 2))
        for j in range(FRAMES):
            present = rng.random(6) > .2
            if j % 13 == 7:
                present[:] = False  # an empty frame
            for car in np.flatnonzero(present):
                x, y = cars[car] + velocity[car]*frame_time[j]
                rows.append([100*i + car, x, y, np.arctan2(*velocity[car][::-1]), 4.5, 1.9])
            counts.append(int(present.sum()))
    boxes = np.asarray(rows, float).reshape(-1, 6)
    return warm, ts, boxes, np.r_[0, np.cumsum(counts)]


class Probe:
    """A v1 policy whose plan depends on both the ego features and the nearby actors."""

    def plan(self, mode, pose, raw, actors):
        t = .5*np.arange(1, 7)
        speed = np.clip(raw[:, 17], 0, 15)
        lateral = .05*actors[:, :, -1, 1].sum(1)
        return np.stack([speed[:, None]*t, lateral[:, None]*t/3], -1)


class Recorder:
    """A v2 planner that records a digest of every context it sees."""

    def __init__(self):
        self.seen = []

    def plan(self, context):
        h = hashlib.sha256()
        for a in (context.state, context.history, context.times, context.boxes, context.offsets):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(repr(context.frames).encode())
        self.seen.append((context.tick, h.hexdigest()))
        t = .5*np.arange(1, 7)
        return np.stack([np.tile(2*t, (len(context.state), 1)), np.zeros((len(context.state), 6))], -1)


class Visible(unittest.TestCase):
    def test_later_frames_are_emptied_and_layout_kept(self):
        _, _, boxes, offsets = episodes()
        for upto in (4, 9, 64):
            kept, new = visible(boxes, offsets, upto)
            self.assertEqual(len(new), len(offsets))
            counts, new_counts = np.diff(offsets).reshape(-1, FRAMES), np.diff(new).reshape(-1, FRAMES)
            np.testing.assert_array_equal(new_counts[:, :upto+1], counts[:, :upto+1])
            self.assertEqual(new_counts[:, upto+1:].sum(), 0)
            for i in range(len(counts)):
                for j in range(upto+1):
                    np.testing.assert_array_equal(kept[new[i*FRAMES+j]:new[i*FRAMES+j+1]],
                                                  boxes[offsets[i*FRAMES+j]:offsets[i*FRAMES+j+1]])


class Equivalence(unittest.TestCase):
    def test_wrapped_v1_policy_reproduces_run_with(self):
        warm, ts, boxes, offsets = episodes()
        old = run_with(Probe(), Pursuit(), warm, ts, boxes, offsets)
        new = run_v2(V1Policy(Probe()), Pursuit(), warm, ts, boxes, offsets)
        np.testing.assert_array_equal(old, new)

    def test_on_plan_hook_through_the_adapter(self):
        warm, ts, boxes, offsets = episodes(seed=1)

        def hook(state, raw, local, tick):
            return local*(1 + .01*np.tanh(raw[:, 17]))[:, None, None]

        adapter = V1Policy(Probe())
        old = run_with(Probe(), Pursuit(), warm, ts, boxes, offsets, on_plan=hook)
        new = run_v2(adapter, Pursuit(), warm, ts, boxes, offsets,
                     on_plan=lambda state, ctx, local, tick: hook(state, adapter.raw, local, tick))
        np.testing.assert_array_equal(old, new)


class NoFutureLeak(unittest.TestCase):
    def changed_after(self, boxes, offsets, frame, how):
        """A copy where every row after the given frame is moved, or removed."""
        counts = np.diff(offsets)
        frames = np.tile(np.arange(FRAMES), len(counts)//FRAMES)
        later = np.repeat(frames > frame, counts)
        if how == "move":
            moved = boxes.copy()
            moved[later, 1:3] += 7.
            return moved, offsets
        return boxes[~later], np.r_[0, np.cumsum(np.where(frames > frame, 0, counts))]

    def test_contexts_ignore_later_frames(self):
        warm, ts, boxes, offsets = episodes(seed=2)
        base = Recorder()
        run_v2(base, Pursuit(), warm, ts, boxes, offsets)
        for tick in (0, 5, 30):
            for how in ("move", "remove"):
                other = Recorder()
                run_v2(other, Pursuit(), warm, ts, *self.changed_after(boxes, offsets, 4 + tick, how))
                same = [a == b for a, b in zip(base.seen, other.seen)]
                self.assertTrue(all(s for (t, _), s in zip(base.seen, same) if t <= tick), (tick, how))
                self.assertFalse(all(same), "the change should reach later contexts")


class Tokens(unittest.TestCase):
    def context(self, rows_by_frame, pose=(10., 5., np.pi/2)):
        """One clip whose ego stands still at pose, with given rows per frame."""
        warm = np.tile(np.array(pose), (1, 5, 1))
        ts = np.array([[-2., -1.5, -1., -.5, 0.]])
        counts = [len(rows_by_frame.get(j, [])) for j in range(FRAMES)]
        rows = [r for j in range(FRAMES) for r in rows_by_frame.get(j, [])]
        boxes = np.asarray(rows, float).reshape(-1, 6)
        captured = []

        class Grab:
            def plan(self, context):
                captured.append(context)
                return np.zeros((1, 6, 2))

        run_v2(Grab(), Pursuit(), warm, ts, boxes, np.r_[0, np.cumsum(counts)])
        return captured[0]

    def test_ego_frame_selection_and_matching(self):
        # The ego at (10, 5) faces +y. Car 1 is 10 m ahead, car 2 is 3 m to the left (−x in
        # map coordinates), car 3 is 80 m away and must be dropped.
        rows = {j: [[1, 10, 15, np.pi/2, 4.5, 1.9], [2, 7, 5, np.pi, 4., 1.8], [3, 10, 85, 0, 5, 2]]
                for j in range(5)}
        rows[0] = rows[0][1:]  # car 1 is not seen in the oldest frame
        tokens = scene_tokens(self.context(rows), k=4)
        self.assertEqual(tokens.mask[0].tolist(), [True, True, False, False])
        self.assertEqual(tokens.ids[0, :2].tolist(), [2, 1])  # nearest first
        np.testing.assert_allclose(tokens.agents[0, 0, -1, :6], [0, 3, 0, 1, 4., 1.8], atol=1e-12)
        np.testing.assert_allclose(tokens.agents[0, 1, -1, :6], [10, 0, 1, 0, 4.5, 1.9], atol=1e-12)
        self.assertEqual(tokens.agents[0, 1, :, 6].tolist(), [0, 1, 1, 1, 1])
        np.testing.assert_allclose(tokens.ego[0, -1], [0, 0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(tokens.times[0], [-2, -1.5, -1, -.5, 0])

    def test_empty_scene(self):
        tokens = scene_tokens(self.context({}), k=3)
        self.assertFalse(tokens.mask.any())
        self.assertEqual(tokens.agents.shape, (1, 3, 5, 7))


if __name__ == "__main__":
    unittest.main()
