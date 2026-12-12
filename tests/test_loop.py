import unittest
import numpy as np
from src.models.bicycle import DT, step, pursuit, world_plan, intersects, CENTER


class Dynamics(unittest.TestCase):
    def test_coast_and_limits(self):
        state = np.array([[4.,7.,np.pi/2,3.,0.,0.]])
        nxt = step(state,np.zeros((1,2)))
        np.testing.assert_allclose(nxt[0,:2],[4,7+3*DT])
        nxt = step(state,np.array([[10.,9.]]))
        self.assertAlmostEqual(nxt[0,4],.55*DT)
        self.assertAlmostEqual(nxt[0,5],4*DT)
        self.assertGreater(nxt[0,2],state[0,2])
        for _ in range(50):
            nxt = step(nxt,np.array([[-10.,0.]]))
        self.assertEqual(nxt[0,3],0)

    def test_feedback(self):
        state = np.array([[0.,0.,0.,5.,0.,0.]])
        local = np.zeros((1,6,2))
        local[0,:,0] = np.arange(1,7)*2.5
        plan = world_plan(state[:,:3],local)
        np.testing.assert_allclose(pursuit(state,plan,0.),0)
        state[0,1] = 1
        self.assertLess(pursuit(state,plan,0.)[0,1],0)

    def test_oriented_boxes(self):
        ego = np.zeros((3,3))
        actor = np.array([[CENTER,2.5,0,5,2],[CENTER,2.5,np.pi/2,5,2],
                          [CENTER+7,0,.3,5,2]])
        np.testing.assert_array_equal(intersects(ego,actor),[False,True,False])


class Feedback(unittest.TestCase):
    def test_no_future_actors(self):
        try:
            from experiments.closed_loop import run
        except ImportError:
            self.skipTest("Replay dependencies not installed")

        class Fake:
            def __init__(self):
                self.observed = []

            def plan(self, mode, state, raw, actors):
                self.observed.append((state.copy(),raw.copy()))
                return np.zeros((len(raw),6,2))

        warm = np.zeros((1,5,3))
        ts = np.arange(-4,1)[None,:]*.5
        warm[0,:,0] = ts[0]*3
        boxes = np.zeros((65,6))
        boxes[:,0] = 1
        boxes[:,1] = 15
        policy = Fake()
        result = run(policy,"one",warm,ts,boxes,np.arange(66))
        self.assertEqual(len(policy.observed),12)
        np.testing.assert_allclose(policy.observed[1][0],result[:,5,:3])
        self.assertAlmostEqual(policy.observed[1][1][0,13],15-result[0,5,0])
        boxes[10:,1] = 3
        other = Fake()
        run(other,"one",warm,ts,boxes,np.arange(66))
        for i in range(2):
            np.testing.assert_array_equal(policy.observed[i][1],other.observed[i][1])
        self.assertFalse(np.array_equal(policy.observed[2][1],other.observed[2][1]))
