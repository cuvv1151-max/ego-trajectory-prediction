import unittest
import torch
from experiments.route_gate import gate,predict,ranker,blend,bank


class RouteGateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.p = torch.randn(4,4,6,2)
        self.z = torch.randn(4,4)
        self.extra = torch.randn_like(self.p)
        self.v = torch.tensor([0.,.5,1.25,2.])
        self.head = ranker()

    def score(self,m):
        return predict(self.p,self.z,self.extra,torch.arange(4),torch.zeros(4,143),
                       self.v,self.head,m)

    def test_boundaries(self):
        torch.testing.assert_close(gate(self.v,"hard"),torch.tensor([0.,1.,1.,1.]))
        torch.testing.assert_close(gate(self.v,"soft"),torch.tensor([0.,0.,.5,1.]))

    def test_recovery(self):
        orig = blend(self.p,self.z.softmax(1))
        a,b = bank(self.p,self.z,self.extra,4)
        mapped = blend(a,b.softmax(1))
        for mode in ("map8","rank"):
            torch.testing.assert_close(self.score(mode)[0],mapped)
        for mode in ("hard","rank_gate"):
            y,_,mass = self.score(mode)
            self.assertTrue(torch.equal(y[0],orig[0]))
            self.assertEqual(mass[0],0)
            torch.testing.assert_close(y[1:],mapped[1:])
        torch.testing.assert_close(self.score("soft")[0][2],(orig[2]+mapped[2])/2)

    def test_rank_does_not_override_stop(self):
        self.head[-1].weight.data.fill_(1)
        a = self.score("rank_gate")
        b = self.score("student")
        self.assertTrue(torch.equal(a[0][0],b[0][0]))
        self.assertTrue(torch.isfinite(a[0]).all())
        self.assertFalse(torch.allclose(a[0][1:],self.score("hard")[0][1:]))

    def test_candidate_identity(self):
        candidates,_ = bank(self.p,self.z,self.extra,4)
        for mode in ("hard","soft","rank","rank_gate"):
            top = self.score(mode)[1]
            self.assertTrue((candidates==top[:,None]).all(-1).all(-1).any(1).all())

