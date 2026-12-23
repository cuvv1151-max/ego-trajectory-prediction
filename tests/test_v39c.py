import unittest
import torch

from v3.temporal import TemporalDiffusion
from v39.attention import MapDiffusion
from v39.geometry import relations


class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.net = MapDiffusion(width=16,layers=1,heads=2,dropout=0.).eval()
        self.cross = self.net.encoder.cross
        a = torch.zeros(2,3,5,7)
        a[0,:2,:,[2,6]] = 1
        a[0,1,:,0] = 20
        lanes = torch.zeros(2,3,10,4)
        lanes[...,2] = 1
        lanes[:,1,:,1] = 2
        self.b = dict(ego=torch.randn(2,5,4),speed=torch.ones(2),
                      times=torch.arange(-4,1).float().repeat(2,1)/2,
                      agents=a,agent_mask=a[:,:,-1,6].bool(),
                      lanes=lanes,lane_flags=torch.zeros(2,3,4),
                      lane_mask=torch.tensor([[True,True,False],[False]*3]))
        self.x,self.y = torch.randn(2,3,16),torch.randn(2,3,16)

    def test_mass_and_identity(self):
        r = relations(self.b)
        out,w = self.cross(self.x,self.y,r,return_weights=True)
        torch.testing.assert_close(w.sum(-1),r.matched[:,None].expand(-1,2,-1).float())
        self.assertTrue((w.masked_select(~r.valid[:,None])==0).all())
        self.assertTrue(torch.equal(out[~r.matched],self.x[~r.matched]))
        self.assertFalse(torch.equal(out[0,0],self.x[0,0]))

    def test_single_segment_geometry(self):
        self.b["lane_mask"][:,1] = False
        first = self.cross(self.x,self.y,relations(self.b))
        self.b["lanes"][:,0,:,1] += 1
        second = self.cross(self.x,self.y,relations(self.b))
        self.assertFalse(torch.allclose(first[0,0],second[0,0]))

    def test_order_and_padding(self):
        b = dict(self.b)
        for k in ("lanes","lane_flags","lane_mask"):
            b[k] = b[k][:,[2,0,1]]
        for k in ("agents","agent_mask"):
            b[k] = b[k][:,[1,2,0]]
        b["lanes"][~b["lane_mask"]] = float("nan")
        b["lane_flags"][~b["lane_mask"]] = float("nan")
        torch.testing.assert_close(self.net.encoder(b),self.net.encoder(self.b)[:,[0,2,3,1,6,4,5]])

    def test_baseline_if_unmatched(self):
        ref = TemporalDiffusion("attention",width=16,layers=1,heads=2,dropout=0.).eval()
        self.net.load_state_dict(ref.state_dict(),strict=False)
        self.b["lanes"][...,0] = 40
        # Nonzero padding can differ internally, but never in a visible token.
        visible = torch.cat([torch.ones(2,1,dtype=torch.bool),self.b["agent_mask"],self.b["lane_mask"]],1)
        torch.testing.assert_close(self.net.encoder(self.b)[visible],ref.encoder(self.b)[visible])
        self.b["lanes"][~self.b["lane_mask"]] = 0.
        torch.testing.assert_close(self.net.encoder(self.b),ref.encoder(self.b))

    def test_no_slots(self):
        for fields in (("lanes","lane_mask","lane_flags"),("agents","agent_mask")):
            b = dict(self.b)
            for key in fields:
                b[key] = b[key][:,:0]
            self.assertTrue(self.net.encoder(b).isfinite().all())

    def test_backward(self):
        self.net.train()
        opt = torch.optim.AdamW(self.net.parameters())
        for _ in range(2):
            opt.zero_grad()
            self.net.loss(self.b,torch.randn(2,6,2)).mean().backward()
            opt.step()
        for p in self.cross.parameters():
            self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(p.grad.abs().sum().item(),0)

