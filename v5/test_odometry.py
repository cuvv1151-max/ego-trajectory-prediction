import unittest

import numpy as np

from v5.odometry import align, apply, predict, rigid, target, voxel
from v5.evaluate import evaluate


class OdometryTests(unittest.TestCase):
    def test_known_motion(self):
        a,b = np.meshgrid(np.arange(-4,4,.2),np.arange(-4,4,.2))
        plane = np.column_stack([a.ravel(),b.ravel(),np.full(a.size,5.)])
        walls = np.vstack([np.roll(plane,i,axis=1) for i in range(3)])
        truth = rigid([.01,-.02,.03],[.14,-.12,.1])
        cloud = apply(np.linalg.inv(truth),walls)
        estimate,*_ = align(cloud,target(walls),np.eye(4))
        np.testing.assert_allclose(estimate,truth,atol=1e-5)
        with self.assertRaises(ValueError):
            align(plane,target(plane),np.eye(4))

    def test_longer_interval(self):
        pose = rigid([0,0,0],[.5,0,0])
        self.assertAlmostEqual(predict(np.eye(4),pose,2)[0,3],1.5)

    def test_voxel(self):
        self.assertEqual(len(voxel(np.array([[-.2,0,0],[.1,0,0],[.15,0,0]]),.5)),2)

    def test_first_pose_alignment(self):
        t=np.arange(41)*50000
        poses=np.stack([rigid([0,0,0],[i,0,0]) for i in range(len(t))])
        ref=rigid([0,0,1],[100,200,3]) @ poses
        s,_,_=evaluate(t,poses,ref)
        self.assertLess(s['ate_rmse_m'],1e-10)
        self.assertEqual(s['pairs_1s'],21)
        poses[:,0,3]*=1.1
        s,_,_=evaluate(t,poses,ref)
        self.assertAlmostEqual(s['rpe_1s_translation_rmse_m'],2)
        self.assertAlmostEqual(s['final_position_error_m'],4)
