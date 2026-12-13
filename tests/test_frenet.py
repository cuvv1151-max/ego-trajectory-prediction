import unittest
import numpy as np
from src.features.frenet import features, context


class LaneFeaturesTest(unittest.TestCase):
    def test_signed_tangent_and_speed_drop(self):
        # Lead yaw 30 degrees, map heading 60 degrees. Ego moves east.
        poses = np.zeros((3,3))
        poses[-2,0] = -4
        ego,lead = np.zeros(7),np.zeros(7)
        ego[1],lead[1],lead[2] = -.2,.4,np.pi/6
        tr = np.zeros((3,6))
        tr[:,3] = np.pi/6
        tr[:,1:3] = [10.,5.] - np.array([0.,2.,5.])[:,None]*[.5,np.sqrt(3)/2]
        cart,lane = features(poses,np.array([-1.,-.5,0.]),14.,ego,lead,tr,True)
        np.testing.assert_allclose(lane,[1,.7,.3,.3,.8,.8,.4,1.,0.,1.],atol=1e-6)
        self.assertAlmostEqual(cart[6],.2)

    def test_original_input_and_missing_candidate(self):
        x = np.zeros((1,21))
        x[0,6],x[0,11] = -1,.5
        times = np.arange(-2,.1,.5)[None,:]
        hist = np.zeros((1,5,3))
        hist[0,:,0] = times[0]*2
        boxes = np.array([[1.,8+i,2.5,0,4,2] for i in range(5)])
        line = np.array([[-10.,0.],[20.,0.]])
        ring = np.array([[-10.,-3.],[20.,-3.],[20.,3.],[-10.,3.],[-10.,-3.]])
        args = hist,times,boxes,np.arange(6),range(5),({1:line},{1:ring},[],{1:[]})
        original = x.copy()
        result = context(x,*args)
        np.testing.assert_array_equal(x,original)
        np.testing.assert_allclose(result[0,0],result[0,1])
        self.assertEqual(result[0,1,0],1.)
        x[0,12] = 1
        self.assertFalse(context(x,*args).any())

    def test_zero_correction(self):
        import torch
        from experiments.train_frenet import Head
        model = Head()
        logits,pred = torch.randn(5,4),torch.randn(5,4,6,2)
        torch.testing.assert_close(model(logits,pred,torch.randn(5,10)),logits)
        with torch.no_grad():
            model.weight.fill_(1.)
        torch.testing.assert_close(model(logits,pred,torch.zeros(5,10)),logits)

