import unittest

import torch

from v3.audit import run
from v3.temporal import TemporalDiffusion


class TestTemporal(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = TemporalDiffusion("attention", width=32, layers=1, dropout=0).eval()
        a = torch.randn(2, 3, 5, 7)
        a[..., 6] = 0
        a[0, 0, 2:, 6] = 1
        a[0, 1, :, 6] = 1
        self.b = dict(agents=a, agent_mask=a[..., -1, 6].bool(),
                      ego=torch.randn(2, 5, 4), speed=torch.ones(2),
                      times=torch.arange(-4, 1).float().repeat(2, 1)/2,
                      lanes=torch.randn(2, 2, 10, 4), lane_flags=torch.zeros(2, 2, 4),
                      lane_mask=torch.tensor([[True, False], [False, False]]))

    def test_masked_history(self):
        for mode in ("mean", "attention"):
            enc = TemporalDiffusion(mode, width=32, layers=1).eval().encoder
            a = self.b["agents"].clone()
            a[..., :6][a[..., 6] == 0] = float("nan")
            torch.testing.assert_close(enc(self.b), enc(dict(self.b, agents=a)))

    def test_vehicle_order(self):
        p = [2, 0, 1]
        b = dict(self.b, agents=self.b["agents"][:, p], agent_mask=self.b["agent_mask"][:, p])
        enc = self.model.encoder
        torch.testing.assert_close(enc(b), enc(self.b)[:, [0, 3, 1, 2, 4, 5]])

    def test_empty_neighborhood(self):
        b = self.b.copy()
        for k in ("agents", "agent_mask"):
            b[k] = b[k][:, :0]
        out = self.model.sample(b, torch.randn(2, 16, 6, 2))
        self.assertEqual(tuple(out.shape), (2, 16, 6, 2))
        self.assertTrue(torch.isfinite(out).all())

    def test_gradient_after_zero_initialized_head_updates(self):
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters())
        for _ in range(2):
            opt.zero_grad()
            loss = self.model.loss(self.b, torch.randn(2, 6, 2)).mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()
        grad = self.model.encoder.agent.block.self_attn.in_proj_weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_reject_holdout(self):
        with self.assertRaises(ValueError):
            run("las_vegas")
