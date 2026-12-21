import unittest
import numpy as np
from v5.project57 import indexed
from v5.ground57 import parse
from v5.fusion57 import masks,reference


class FusionTests(unittest.TestCase):
    def test_visibility(self):
        p = np.array([[8.,8.,4.],[4.,4.,2.],[0.,0.,-1.],[40.,40.,2.]])
        ids,uv,d,keep = indexed(p,np.eye(4),np.eye(4),np.eye(3),(20,20))
        np.testing.assert_array_equal(ids[keep],[1])

    def test_invalid(self):
        for s in ('{}','[{"label":"vehicle","bbox_2d":[1,0,0,1]}]',
                  '[{"label":"vehicle","bbox_2d":[0,0,1,1001]}]'):
            with self.assertRaises(ValueError):
                parse(s)

    def test_depth_and_conflict(self):
        uv = np.array([[50,30],[50,50],[50,70],[52,51]])
        z = np.array([8.,8.,8.,20.])
        b = dict(label='pedestrian',bbox_2d=[0,0,1000,1000])
        np.testing.assert_array_equal(masks(uv,z,(100,100),[b],True),[2,2,2,0])
        np.testing.assert_array_equal(masks(uv,z,(100,100),[b,dict(b,label='vehicle')]),[3,3,3,0])

    def test_reference_dimensions(self):
        ann = dict(category='vehicle.car',size=[2,4,2],rotation=[1,0,0,0],translation=[0,0,0])
        np.testing.assert_array_equal(reference(np.array([[1.5,0,0],[0,1.5,0]]),np.eye(4),[ann]),[1,0])
