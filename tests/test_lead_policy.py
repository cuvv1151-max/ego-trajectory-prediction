import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from src.models.lead_policy import interactions, LeadActorCritic
from src.models.ppo import ActorCritic


class LeadTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(4, 21)
        self.x[:, 8:12] = .5
        self.x[:, 12:17] = torch.tensor([1., 10., 0., 1., 1.])
        self.pred = torch.zeros(4, 4, 6, 2)
        self.pred[:, :, -1, 0] = torch.tensor([0., 2., 4., 8.])

    def test_gate(self):
        self.x[0, 12] = 0
        self.x[1, 15] = 0
        self.x[2, 7] = .25
        z = interactions(self.x, self.pred)
        self.assertEqual(z[:3].count_nonzero(), 0)
        torch.testing.assert_close(z[3, 1], torch.tensor([1., 1., 0., 2., 1., 1., 0.]))
        torch.testing.assert_close(z[3, 3], z[3, 1] * 3)

    def test_speed_slope_and_contiguous_stop(self):
        self.x[:, 4] = -1
        self.x[:, 6] = -.1
        self.x[:, 19:] = torch.tensor([1., .8])
        z = interactions(self.x, self.pred)
        torch.testing.assert_close(z[0, 1], torch.tensor([1.2, 1., .4, .5, 1., 1., 1.]))

    def test_prior_and_permutation(self):
        torch.manual_seed(17)
        base = ActorCritic(3)
        torch.manual_seed(17)
        net = LeadActorCritic(10)
        x = torch.randn(4, 4, 10)
        prior = torch.randn(4, 4)
        a, v = base(x[:, :, :3], prior)
        b, w = net(x, prior)
        torch.testing.assert_close(a.probs, b.probs)
        torch.testing.assert_close(v, w)
        with torch.no_grad():
            net.adjust.fill_(.1)
        c, _ = net(x, prior)
        d, _ = net(x.flip(1), prior.flip(1))
        torch.testing.assert_close(c.probs.flip(1), d.probs)
