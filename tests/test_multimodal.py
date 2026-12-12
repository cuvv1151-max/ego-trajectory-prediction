import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional PyTorch tests")
from src.models.multimodal import Modes, metrics, wta


class MultiTests(unittest.TestCase):
    def test_selection(self):
        y = torch.zeros(1,6,2)
        pred = torch.zeros(1,2,6,2)
        pred[0,0,:5,0] = 6
        pred[0,0,-1,0] = 2
        pred[0,1,-1,0] = 3
        m = metrics(pred,torch.tensor([[0.,1.]]),y)
        self.assertAlmostEqual(m["minADE"].item(),.5)
        self.assertEqual(m["FDE"].item(),3)
        self.assertEqual(m["minFDE"].item(),2)
        self.assertEqual(m["miss"].item(),1)
        self.assertEqual(m["minMiss"].item(),0)

    def test_winner_only(self):
        y = torch.zeros(1,6,2)
        pred = torch.ones(1,2,6,2)
        pred[:,1] *= 3
        pred.requires_grad_()
        logits = torch.zeros(1,2,requires_grad=True)
        wta(pred,logits,y).backward()
        self.assertEqual(pred.grad[:,1].abs().sum(),0)
        self.assertLess(logits.grad[0,0],0)
        self.assertGreater(logits.grad[0,1],0)

    def test_shapes_and_single_mode(self):
        for k in (1,4):
            model = Modes(k)
            paths, logits = model(torch.randn(3,48),torch.randn(3,5,24),
                                  torch.zeros(3,6,2),torch.ones(6,2))
            self.assertEqual(paths.shape,(3,k,6,2))
            torch.testing.assert_close(logits.softmax(1).sum(1),torch.ones(3))
            m = metrics(paths,logits,torch.zeros(3,6,2))
            self.assertTrue(torch.all(m["minADE"]<=m["ADE"]))
            if k==1:
                torch.testing.assert_close(m["minADE"],m["ADE"])
