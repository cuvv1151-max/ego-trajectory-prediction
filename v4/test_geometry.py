import unittest
import numpy as np
from v4.audit import transform, project


class Geometry(unittest.TestCase):
    def test_pose(self):
        s = 2**-0.5
        pose = transform(dict(rotation=[s,0,0,s], translation=[1,2,3]))
        np.testing.assert_allclose(pose @ [1,0,0,1], [1,3,3,1])

    def test_invalid_rotation(self):
        with self.assertRaises(ValueError):
            transform(dict(rotation=[0]*4, translation=[0]*3))

    def test_motion_and_visibility(self):
        camera = np.eye(4)
        camera[0,3] = 1
        K = np.array([[100,0,50],[0,100,50],[0,0,1]])
        uv,z = project(np.array([[0,0,10],[1,0,-10],[6,0,10],[0,0,1]]),
                       np.eye(4),camera,K,(100,100))
        np.testing.assert_allclose(uv,[[40,50]])
        np.testing.assert_allclose(z,[10])
