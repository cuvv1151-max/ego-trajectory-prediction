"""Permutation-equivariant scoring of a fixed trajectory set."""
import torch
from torch import nn


def features(x, a, pred, logits, road, maps):
    # Ego displacement from t0, nominal 0.5 s prediction steps.
    hist_v = -x[:,6:8]/x[:,11:12]
    speed = hist_v.norm(dim=-1)
    time = torch.arange(1,7,dtype=x.dtype,device=x.device)*.5
    cv = hist_v[:,None,:]*time[:,None]
    v = torch.diff(pred,dim=2,prepend=torch.zeros_like(pred[:,:,:1]))*2
    initial = hist_v[:,None,None,:].expand(-1,pred.size(1),1,-1)
    acc = torch.diff(v,dim=2,prepend=initial)*2
    jerk = torch.diff(acc,dim=2)*2
    probability = logits.softmax(1)
    dist = (pred[:,:,None]-pred[:,None]).norm(dim=-1).mean(-1)
    risk = (dist*probability[:,None]).sum(2)
    rel = pred-cv[:,None]
    common = torch.cat([hist_v,x[:,17:19],speed[:,None]],1)
    core = torch.stack([
        probability, risk, dist.mean(2), pred[:,:,-1,0], pred[:,:,-1,1].abs(),
        rel[:,:,-1,0],rel[:,:,-1,1].abs(),rel.norm(dim=3).mean(2),
        v[:,:,0,0],v[:,:,-1,0],acc.norm(dim=3).mean(2),
        jerk.norm(dim=3).mean(2),pred.norm(dim=3).amax(2)
    ],2)
    k = pred.size(1)
    motion = torch.cat([core,common[:,None].expand(-1,k,-1)],2)

    # Top-5 positions use 40 m units in a fixed current ego frame.
    valid = (a[:,:,-1,4]>0)&(a[:,:,-2,4]>0)
    xy = a[:,:,-1,:2]*40
    vel = (xy-a[:,:,-2,:2]*40)/x[:,None,11:12]
    projected = xy[:,:,None]+vel[:,:,None]*time[:,None]
    gap = (projected[:,None]-pred[:,:,None]).norm(dim=-1)
    near = gap.masked_fill(~valid[:,None,:,None],40.).amin((2,3)).clamp_max(40.)
    lead = torch.cat([x[:,12:17],x[:,19:21],valid.any(1,keepdim=True).float(),
                      ((x[:,19]>0)&(x[:,20]>.5)).float()[:,None]],1)
    social = torch.cat([lead[:,None].expand(-1,k,-1),near[:,:,None]],2)
    geo = torch.cat([maps,road[:,None].expand(-1,k,-1)],2)
    return motion,social,geo


class Ranker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,24),
                                 nn.SiLU(),nn.Linear(24,1))

    def forward(self, x):
        cost = self.net(x).squeeze(-1)
        return cost-cost.mean(1,keepdim=True)
