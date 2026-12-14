import unittest
import numpy as np
from experiments.history56 import controls, target, update_hold
from src.models.bicycle import step, pursuit, world_plan, DT


class ProbeTests(unittest.TestCase):
    def test_latch_and_speed_exit(self):
        left = 0
        active = []
        for i in range(5):
            state, left = update_hold(np.array([i == 0]*2), np.array([True, i != 1]), left)
            active.append(state)
        np.testing.assert_array_equal(np.stack(active).T,
                                      [[1,1,1,0,0],[1,0,0,0,0]])

    def test_preview_only_changes_active_speed_point(self):
        p = np.arange(24, dtype=float).reshape(2,6,2)
        q = target(p, np.array([True,False]), "preview")
        np.testing.assert_array_equal(q[1], p[1])
        np.testing.assert_array_equal(q[0,2:], p[0,2:])
        np.testing.assert_allclose(q[0,1], p[0,2]/1.5)
        np.testing.assert_array_equal(p[0,1], [2,3])

    def test_reconstruction_and_reverse_target(self):
        p = np.zeros((2,12,6,2))
        p[:, :, 1, 0] = np.array([[1.],[-1.]])
        trace = [np.zeros((2,6))]
        for i in range(60):
            if i%5 == 0:
                wp = world_plan(trace[-1][:,:3], p[:,i//5])
            trace.append(step(trace[-1], pursuit(trace[-1],wp,i%5*DT)))
        trace = np.stack(trace,1)
        cmd, goal = controls(trace,p)
        np.testing.assert_allclose(goal[:,0], [1,0])
        np.testing.assert_allclose(cmd[:,0], [2,0])
        trace[0,2,3] += .01
        with self.assertRaises(AssertionError):
            controls(trace,p)
