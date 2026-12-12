import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Requires PyTorch")

from src.models.ppo import ActorCritic, imitation_loss, update


class RegularizedPPO(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.net = ActorCritic(5)
        self.x = torch.randn(8, 4, 5)
        self.prior = torch.zeros(8, 4)
        self.demos = (self.x, self.prior, torch.arange(8) % 4)

    def test_auxiliary_actor_gradient_and_rng(self):
        rng = torch.random.get_rng_state()
        loss = imitation_loss(self.net, self.demos, 32, torch.Generator().manual_seed(20))
        torch.testing.assert_close(loss, torch.log(torch.tensor(4.)))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        loss.backward()
        self.assertGreater(self.net.actor[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.net.critic.parameters()))

    def test_invalid_settings(self):
        for weight in (-.1, .1):
            with self.assertRaises(ValueError):
                update(self.net, None, [], None, bc_weight=weight)

    def test_zero_is_unregularized_and_positive_changes_actor(self):
        from copy import deepcopy
        with torch.no_grad():
            p, v = self.net(self.x, self.prior)
            a = p.sample()
            batch = [(self.x, self.prior, a, p.log_prob(a), v)]
        reward = torch.arange(8).float()[None]
        def run(**kwargs):
            torch.manual_seed(17)
            model = deepcopy(self.net)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            update(model, opt, batch, reward, **kwargs)
            return model.actor[-1].weight.detach(), torch.random.get_rng_state()
        base, state = run()
        zero, _ = run(bc_weight=0., demos=self.demos)
        reg, end = run(bc_weight=1., demos=self.demos, generator=torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(base, zero))
        self.assertFalse(torch.allclose(base, reg))
        self.assertTrue(torch.equal(state, end))
