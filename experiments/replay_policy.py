"""Rebuild history and infer trajectories at simulated poses."""
import numpy as np
import torch
from experiments.train_joint import OUT, checkpoint
from experiments.train_hdmap import expand, clear_lead
from experiments.prepare_hdmap import filter_lead
from experiments.prepare_ranking import map_features
from experiments.rank_candidates import folds
from src.features.observations import observations
from src.features.hdmap import match, reachable
from src.models.multimodal import Modes
from src.models.ranking import features, Ranker


class Policy:
    def __init__(self, layers, drives, seed, load_rankers=True):
        self.layers = layers
        self.edges = reachable(layers[3],layers[0])
        self.fold = folds(drives)
        self.p = torch.load(OUT/f"hdmap_geometry_{seed}.pt",weights_only=True,map_location="cpu")
        self.encoder = expand(checkpoint("mixed",seed))
        self.encoder.load_state_dict(self.p["state"])
        self.encoder.eval()
        self.nets = {}
        for name,k in [("one",1),("multi",4)]:
            net = Modes(k)
            net.load_state_dict(torch.load(OUT/f"{name}_{seed}.pt",weights_only=True,map_location="cpu")["state"])
            self.nets[name] = net.eval()
        self.rankers = []
        if not load_rankers:
            return
        for i in range(5):
            pack = torch.load(OUT/f"rank_full_{seed}_{i}.pt",weights_only=True,map_location="cpu")
            net = Ranker(pack["mean"].numel())
            net.load_state_dict(pack["state"])
            self.rankers.append((net.eval(),pack["mean"],pack["sd"]))

    @torch.inference_mode()
    def candidates(self, mode, pose, raw, actors):
        lines, areas, junctions, _ = self.layers
        road,geo,count,_ = match(pose[:,:2],pose[:,2],lines,areas,junctions)
        removal = filter_lead(raw,pose,road,geo,count,areas,junctions,self.edges)==1
        x = clear_lead(torch.tensor(raw,dtype=torch.float32),removal)
        a = torch.tensor(actors,dtype=torch.float32)
        f = torch.tensor(geo,dtype=torch.float32)
        p = self.p
        u = torch.cat([(x-p["mu"])/p["sd"],((f-p["map_mean"])/p["map_std"]).clamp(-5,5)],1)
        q,mem = self.encoder.encode(u,a)
        base = self.encoder.head(torch.cat([q,mem[:,-1]],1)).view(-1,6,2)*p["scale"]
        base += (-x[:,None,6:8]/x[:,None,11:12])*torch.arange(1,7)[None,:,None]*.5
        net = self.nets["one" if mode=="one" else "multi"]
        pred,logits = net(q,mem,base,p["scale"])
        return pred, logits, x, a, f

    @torch.inference_mode()
    def plan(self, mode, pose, raw, actors):
        pred, logits, x, a, f = self.candidates(mode, pose, raw, actors)
        choice = logits.argmax(1)
        if mode=="ranked":
            assert self.rankers
            maps = torch.from_numpy(map_features(pred.numpy(),pose,self.layers))
            feat = torch.cat(features(x,a,pred,logits,f,maps),2)
            for j,(rank,mu,sd) in enumerate(self.rankers):
                mask = self.fold==j
                choice[mask] = rank(((feat[mask]-mu)/sd).clamp(-6,6)).argmin(1)
        return pred[torch.arange(len(x)),choice].numpy()
