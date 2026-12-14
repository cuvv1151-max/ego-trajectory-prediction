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


class History5(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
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
        scale = (torch.arange(1,7,dtype=seq.dtype)/6).square()
        residual = self.trajectory(h).reshape(-1,6,2)*scale[None,:,None]
        return prior+residual,self.intent(h)

