import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")
from src.models.braking import BrakeHead, context, design
from src.models.ranking import features


class BrakeTest(unittest.TestCase):
    def setUp(self):
        x = torch.zeros(5,21)
        x[:,11] = .5
        x[:,6] = -5
        x[:,12:17] = torch.tensor([1.,20.,0.,1.,-2.])
        x[:,19:21] = torch.tensor([1.,9.])
        x[1,16] = 2
        x[2,12] = 0
        x[3,15] = 0
        x[4,6] = -.49
        self.pred = torch.zeros(5,4,6,2)
        self.pred[:,1,-1,0] = 6
        z = torch.cat(features(x,torch.zeros(5,5,5,5),self.pred,torch.zeros(5,4),
                               torch.zeros(5,7),torch.zeros(5,4,6)),2)
        self.obs = z.sign()*z.abs().log1p()

    def test_time_and_drop(self):
        valid,terms = context(self.obs)
        self.assertEqual(valid.tolist(),[True,True,False,False,False])
        torch.testing.assert_close(terms[0,5:],torch.tensor([.3,1.,1.,.5]))
        self.assertEqual(terms[1,5],0)
        self.assertEqual(terms[1,7],0)
        self.assertFalse(terms[2:].any())

    def test_neutral_and_shorter(self):
        logits = torch.zeros(5,4)
        for mode in ("motion","timing"):
            terms = design(self.obs,self.pred,mode)
            head = BrakeHead(mode)
            torch.testing.assert_close(head(logits,terms),logits)
            with torch.no_grad():
                head.weight[0] = 1.
            out = head(logits,terms)
            self.assertGreater(out[0,0],out[0,1])
            torch.testing.assert_close(out[2:],logits[2:])

    def test_missing_trend_and_tiny_gap(self):
        self.obs[:,:,23] = 0.
        self.obs[:,:,19] = 1e-8
        _,x = context(self.obs)
        self.assertTrue(torch.isfinite(x).all())
        self.assertFalse(x[:,7:].any())
        self.assertEqual(x[0,5],3.)

