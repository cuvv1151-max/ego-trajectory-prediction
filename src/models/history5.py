"""Four measured intervals from five observed poses. Local x is forward."""
import torch
from torch import nn


def history(raw):
    r = torch.as_tensor(raw,dtype=torch.float32)
    xy = torch.cat([r[:,:8].reshape(-1,4,2),r.new_zeros(len(r),1,2)],1)
    dt = r[:,8:12,None]
    velocity = xy.diff(dim=1)/dt
    prior = velocity[:,-1:, :]*torch.arange(1,7,dtype=r.dtype)[None,:,None]*.5
    seq = torch.cat([xy[:,1:]/10,velocity/10,dt],2)
    return seq,prior


ENVELOPES = ("quadratic", "linear", "flat", "adaptive")


def envelope(prior, kind):
    """B x 6 x 1 (or broadcastable). Prior starts at 0.5 seconds."""
    t = prior.new_tensor([1, 2, 3, 4, 5, 6])[None, :, None] / 6
    if kind == "quadratic":
        return t.square()
    if kind == "linear":
        return t
    if kind == "flat":
        return torch.ones_like(t)
    if kind == "adaptive":
        speed = 2 * prior[:, :1].norm(dim=-1, keepdim=True)
        return torch.lerp(t, t.square(), speed.clamp(0, 1))
    raise ValueError(kind)


class History5(nn.Module):
    def __init__(self,mode,scale_kind="quadratic"):
        super().__init__()
        self.mode = mode
        self.scale_kind = scale_kind
        if mode=="mlp":
            self.encoder = nn.Sequential(nn.Flatten(),nn.Linear(20,60),nn.SiLU(),nn.Linear(60,16))
        elif mode=="gru":
            self.encoder = nn.GRU(5,23,batch_first=True)
            self.project = nn.Linear(23,16)
        elif mode=="transformer":
            self.project = nn.Linear(5,16)
            self.position = nn.Parameter(torch.randn(1,4,16)*.1)
            self.encoder = nn.TransformerEncoderLayer(16,4,32,batch_first=True,dropout=0.)
        else:
            raise ValueError(mode)
        self.fuse = nn.Sequential(nn.Linear(16+12+16,32),nn.SiLU())
        self.trajectory = nn.Linear(32,12)
        self.intent = nn.Linear(32,6)
        nn.init.zeros_(self.trajectory.weight)
        nn.init.zeros_(self.trajectory.bias)

    def forward(self,seq,prior,context):
        if self.mode=="mlp":
            h = self.encoder(seq)
        elif self.mode=="gru":
            h = self.project(self.encoder(seq)[0][:,-1])
        else:
            h = self.encoder(self.project(seq)+self.position)[:,-1]
        h = self.fuse(torch.cat([h,context],1))
        scale = envelope(prior, self.scale_kind)
        residual = self.trajectory(h).reshape(-1,6,2)*scale
        return prior+residual,self.intent(h)
