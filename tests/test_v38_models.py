import unittest

import numpy as np

from v3_reports.v38_models import forecasts, H


class MotionModelTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(-4, 1)[None]*.5
        self.hist = np.zeros((1, 5, 3))
        self.hist[0, :, 0] = self.times[0]*2

    def run_model(self, v=2., acc=0.):
        box = np.column_stack([self.hist[:, -1], [[4., 2.]]])
        return forecasts(self.hist, self.times, box, np.array([[v,0.]]),
                         np.array([v]), np.array([acc]))

    def test_constant_speed(self):
        models, gate = self.run_model()
        self.assertEqual(gate[0], "cv")
        for x in models.values():
            np.testing.assert_allclose(x[0,:,0], 2*H)

    def test_stop_without_reverse(self):
        models, gate = self.run_model(acc=-2.)
        self.assertEqual(gate[0], "ca")
        np.testing.assert_allclose(models["hybrid"][0,:,0], [.75,1,1,1,1,1])

    def test_turn_wrap_and_priority(self):
        self.hist[0, -2:, 2] = [np.pi-.05, -np.pi+.05]
        models, gate = self.run_model(acc=1.)
        self.assertEqual(gate[0], "ctrv")
        turn = models["hybrid"][0]
        np.testing.assert_allclose(turn[:,2]-self.hist[0,-1,2], .2*H)
        np.testing.assert_allclose(turn[:,1], 10*(np.cos(.05)-np.cos(.05+.2*H)))

    def test_sparse_track(self):
        self.hist[:, :-1] = np.nan
        models, gate = self.run_model(v=0.)
        self.assertEqual(gate[0], "cv")
        for x in models.values():
            np.testing.assert_array_equal(x, models["cv"])

    def test_low_speed_fitted(self):
        self.hist[0, 1] = np.nan
        models, gate = self.run_model(v=.3)
        self.assertEqual(gate[0], "regression")
        np.testing.assert_allclose(models["hybrid"][0,:,0], 2*H)

    def test_reject_future(self):
        self.times[0,-1] = .1
        with self.assertRaises(ValueError):
            self.run_model()
