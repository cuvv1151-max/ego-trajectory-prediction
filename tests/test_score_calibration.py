import unittest
import torch
from experiments.score_calibration import Scorer, ranking, features, MODES


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.p = torch.arange(96).reshape(2,4,6,2).float()/10
        self.z = torch.tensor([[0.,1.,2.,3.],[-3.,-2.,-1.,0.]])

    def test_fixed_and_initial(self):
        for m in MODES:
            y,t = Scorer(m)(self.z,*features(self.p,self.z))
            scale = 2 if m in ("fixed","adaptive","joint") else 1
            torch.testing.assert_close(y,self.z/scale)

    def test_order_and_bounds(self):
        head = Scorer("adaptive")
        head.temp.weight.data.fill_(10.)
        scores,t = head(self.z,*features(self.p,self.z))
        self.assertTrue(((t>=.6666)&(t<=6.001)).all())
        torch.testing.assert_close(scores.argmax(1),self.z.argmax(1))

    def test_equivariance(self):
        head = Scorer("joint")
        head.rank.weight.data.fill_(.4)
        head.temp.weight.data.fill_(.2)
        a,t = head(self.z,*features(self.p,self.z))
        z = self.z.flip(1)
        b,u = head(z,*features(self.p.flip(1),z))
        torch.testing.assert_close(a.flip(1),b)
        torch.testing.assert_close(t,u)

    def test_margin_direction(self):
        err = torch.tensor([[.1,1.]])
        self.assertEqual(ranking(-err,err).item(),0)
        self.assertGreater(ranking(err,err).item(),0)
        self.assertEqual(ranking(err,torch.zeros_like(err)).item(),0)

