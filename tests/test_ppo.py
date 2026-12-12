import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest("Optional torch tests")
from src.models.ppo import ActorCritic, update, advantages, surrogate


class PPO(unittest.TestCase):
    def test_gae_does_not_cross_episodes(self):
        r = torch.tensor([[0.,1.],[2.,0.]])
        v = torch.tensor([[.5,.2],[.3,.7]])
        a,t = advantages(r,v,gamma=.5,lam=1.)
        torch.testing.assert_close(t,torch.tensor([[1.,1.],[2.,0.]]))
        torch.testing.assert_close(a,t-v)

    def test_clip_both_signs(self):
        ratio = torch.tensor([1.6,.4,1.6,.4])
        a = torch.tensor([1.,-1.,-1.,1.])
        self.assertAlmostEqual(surrogate(ratio,a).item(),(1.2-.8-1.6+.4)/4)

    def test_prior_and_update(self):
        torch.manual_seed(17)
        model = ActorCritic(8)
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        x = torch.randn(32,4,8)
        prior = torch.randn(32,4)
        with torch.no_grad():
            d,v = model(x,prior)
            torch.testing.assert_close(d.probs,prior.softmax(1))
            action = d.sample()
            batch = [(x,prior,action,d.log_prob(action),v)]
        logs = update(model,opt,batch,torch.randn(1,32))
        self.assertTrue(np.isfinite(logs).all())
        changed,value = model(x,prior)
        self.assertFalse(torch.allclose(changed.probs,d.probs))
        swapped,swapped_value = model(x.flip(1),prior.flip(1))
        torch.testing.assert_close(swapped.probs,changed.probs.flip(1))
        torch.testing.assert_close(swapped_value,value)

    def test_sampling_preserves_box_offsets(self):
        try:
            from experiments.train_ppo import sample
        except ImportError:
            self.skipTest("Optional map dependencies")
        data = dict(poses=np.arange(3),times=np.arange(3),
                    boxes=np.arange(390),offsets=np.arange(196)*2)
        batch = sample(data,np.array([2,0]))
        np.testing.assert_array_equal(batch["boxes"],np.r_[260:390,0:130])
        np.testing.assert_array_equal(batch["offsets"],np.arange(131)*2)
