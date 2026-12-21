import unittest
import numpy as np

from v5.deskew53 import deskew
from v5.odometry import rigid
from v5.report53 import local_steps, windows


class DeskewTests(unittest.TestCase):
    def test_static(self):
        p=np.array([[12.,6.,.5],[-2.,.3,0.]])
        np.testing.assert_allclose(deskew(p,np.array([2,44]),64,np.eye(4),.05),p)

    def test_filtered_indices_and_gap(self):
        # Constant 10 m/s. Midpoints 37.5 ms and 12.5 ms before scan end.
        p=np.array([[5.375,1.,0.],[5.125,1.,0.]])
        for dt in (.05,.1):
            T=rigid([0,0,0],[10*dt,0,0])
            result=deskew(p,np.array([31,63]),64,T,dt)
            np.testing.assert_allclose(result,[[5,1,0],[5,1,0]])

    def test_rotation_direction(self):
        # A 0.2 rad yaw step. The midpoint observes a fixed landmark at +0.1 rad.
        p=np.array([[np.cos(.1),np.sin(.1),0.]])
        result=deskew(p,np.array([0]),32,rigid([0,0,.2],[0,0,0]),.05)
        np.testing.assert_allclose(result,[[1,0,0]],atol=1e-12)

    def test_bad_groups(self):
        with self.assertRaises(ValueError):
            deskew(np.zeros((1,3)),np.array([0]),31,np.eye(4),.05)

    def test_window_rotation(self):
        ref=np.stack([rigid([0,0,np.pi/2],[0,0,0]),rigid([0,0,2],[0,11,0])])
        i,j,delta,masks=windows(ref,np.array([0,1000000]))
        np.testing.assert_allclose(delta,[[11,0]],atol=1e-10)
        self.assertTrue(masks['fast'][0] and masks['turn'][0])
        moved=rigid([0,0,.5],[50,15,1])@ref
        np.testing.assert_allclose(local_steps(moved,i,j),delta,atol=1e-10)
