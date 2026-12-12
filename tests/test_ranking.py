import unittest
import numpy as np
try:
    import torch
    import scipy
    import matplotlib
except ImportError:
    raise unittest.SkipTest("Optional trajectory ranking tests")
from experiments.rank_candidates import folds
from src.models.ranking import features, Ranker


class RankingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.x = torch.randn(5,21)
        self.x[:,11] = .5
        self.a = torch.zeros(5,5,5,5)
        self.p = torch.randn(5,4,6,2)
        self.logits = torch.randn(5,4)
        self.road = torch.randn(5,7)
        self.geo = torch.randn(5,4,6)

    def test_permutation(self):
        perm = [3,2,0,1]
        left = features(self.x,self.a,self.p,self.logits,self.road,self.geo)
        right = features(self.x,self.a,self.p[:,perm],self.logits[:,perm],self.road,self.geo[:,perm])
        z = torch.cat(left,2)
        model = Ranker(z.size(-1))
        torch.testing.assert_close(model(z)[:,perm],model(torch.cat(right,2)))
        torch.testing.assert_close(model(z).mean(1),torch.zeros(5),atol=1e-6,rtol=0)

    def test_proximity_masks(self):
        def gap():
            return features(self.x,self.a,self.p,self.logits,self.road,self.geo)[1][:,:,-1]
        self.p.zero_()
        self.a[:,0,-1,4] = 1
        self.a[:,0,-1,0] = 2/40
        torch.testing.assert_close(gap(),torch.full((5,4),40.))
        self.a[:,0,-2,4] = 1
        self.a[:,0,-2,0] = 3/40
        torch.testing.assert_close(gap(),torch.zeros(5,4))

    def test_drive_isolation(self):
        drives = np.repeat([str(i) for i in range(17)],np.arange(1,18))
        ids = folds(drives)
        np.testing.assert_array_equal(ids,folds(drives[::-1])[::-1])
        self.assertEqual(len(set(ids)),5)
        for i in range(5):
            self.assertFalse(set(drives[ids==i]) & set(drives[ids!=i]))
