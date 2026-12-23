import unittest

import numpy as np

from src.simulation.runner_v2 import Context
from v3_reports.v38f_full import ARMS, full, score
from v3_reports.v38f_report import summarize


class Road:
    def outside(self, xy):
        return np.zeros(xy.shape[:-1], bool)


class MotionReplayTests(unittest.TestCase):
    def test_active_remapping_and_time_cutoff(self):
        # The first clip falls back. Both clips share an actor ID.
        frames = (1, 2, 3, 4, 9)
        times = np.array([[-2., -1.5, -1., -.5, 0., .1, .2, .3, .4, .5, np.nan]]*2)
        counts = np.zeros((2, 65), int)
        counts[:, frames] = 1
        boxes = np.array([[1, x, 0, 0, 4, 2] for x in [100.]*5+[3.]*5])
        state = np.zeros((2, 6))
        state[1,3] = 2.
        ctx = Context(5, state, np.zeros((2,5,3)), times[:,frames], frames,
                      boxes, np.r_[0, counts.ravel().cumsum()])
        draws = np.full((2,12,16,6,2), np.nan, np.float32)
        draws[1,1] = 0.
        draws[1,1,15,:,1] = 4.
        for arm in ARMS:
            changes = np.zeros((2,12),bool)
            local = np.zeros((2,6,2))
            local[0] = 42
            result = score(draws, Road(), arm, changes, times)(state, ctx, local, 5)
            np.testing.assert_array_equal(result[0], 42)
            np.testing.assert_array_equal(result[1], draws[1,1,15])
            np.testing.assert_array_equal(changes[:,1], [False,True])

    def test_paired_hold(self):
        base = np.zeros((len(full.KEYS),3,2))
        value = base.copy()
        value[full.KEYS.index("reaches_2m"),:,0] = 1
        masks = {label: np.array([False,False]) for label in
                 ("all","hold","start","creep","moving","near","rolling")}
        masks["hold"][0] = True
        rows = list(summarize("city",np.array([1,2]),masks,base,{"ca":value}))
        row, = [x for x in rows if x[3] == "reaches_2m"]
        self.assertEqual(row[8],1.)
        self.assertEqual(row[-4:], [0,3,0,1])

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            score(None,None,"bad",None,None)
