import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional PyTorch tests")
from experiments.train_joint import schedule


class JointTests(unittest.TestCase):
    def test_matched(self):
        n, m = 20468, 309491
        mixed = list(schedule(n,m,17,"mixed"))
        ordered = list(schedule(n,m,17,"sequential"))
        self.assertEqual(len(mixed),2400)
        self.assertEqual([len(v) for v in mixed],[len(v) for v in ordered])
        self.assertTrue(all(int((v<n).sum())*2 == len(v) for v in mixed))
        a,b = torch.cat(mixed),torch.cat(ordered)
        self.assertTrue(torch.equal(a[::2],b[:15*n]))
        self.assertTrue(torch.equal(a[1::2],b[15*n:]))
        self.assertTrue(torch.all(torch.bincount(a[::2],minlength=n)==15))
        self.assertEqual(len(torch.unique(a[1::2])),15*n)
        self.assertTrue(torch.all((a[1::2]>=n)&(a[1::2]<n+m)))

    def test_reproducible(self):
        a,b,c = [torch.cat(list(schedule(26,70,s,"mixed"))) for s in (17,17,37)]
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.equal(a,c))
