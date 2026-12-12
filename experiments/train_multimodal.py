"""Fit a best-of-four decoder to frozen map representations on Pittsburgh train."""
import argparse
import numpy as np
import torch
from src.models.multimodal import Modes, metrics, wta
from experiments.train_hdmap import inputs, expand, clear_lead
from experiments.train_joint import OUT, SEEDS, checkpoint, verified


@torch.no_grad()
def encode(data, seed, filtered):
    x, a, _, b, groups, _, f = data
    p = torch.load(OUT/f"hdmap_geometry_{seed}.pt", map_location="cpu", weights_only=True)
    assert p["digest"] == verified() and p["seed"] == seed and p["variant"] == "geometry"
    encoder = expand(checkpoint("mixed", seed))
    encoder.load_state_dict(p["state"])
    encoder.eval()
    if filtered:
        x = clear_lead(x, groups["removed"])
    geo = ((f-p["map_mean"])/p["map_std"]).clamp(-5, 5)
    u = torch.cat([(x-p["mu"])/p["sd"], geo], 1)
    chunks = [encoder.encode(u[i:i+1024], a[i:i+1024]) for i in range(0,len(x),1024)]
    q, mem = [torch.cat(t) for t in zip(*chunks)]
    single = encoder.head(torch.cat([q,mem[:,-1]],1)).view(-1,6,2)
    return q, mem, torch.as_tensor(b,dtype=torch.float32)+single*p["scale"], p["scale"]


@torch.no_grad()
def replay(net, dev, seed, prefix):
    q, mem, base, scale = encode(dev,seed,True)
    net.eval()
    chunks = [net(q[i:i+1024], mem[i:i+1024], base[i:i+1024],scale)
              for i in range(0,len(q),1024)]
    pred, logits = [torch.cat(t) for t in zip(*chunks)]
    assert torch.isfinite(pred).all() and torch.isfinite(logits).all()
    truth = torch.as_tensor(dev[2],dtype=torch.float32)
    with np.load(OUT/"dev.npz") as d:
        np.savez(OUT/f"{prefix}_dev_{seed}.npz", pred=pred.numpy(), logits=logits.numpy(),
                 single=base.numpy(), T=d["T"])
    print(seed,{k:round(v.mean().item(),5) for k,v in metrics(pred,logits,truth).items()},flush=True)


def main(k):
    prefix = 'multi' if k == 4 else 'one'
    torch.set_num_threads(3)
    train, dev = inputs("train"), inputs("dev")
    truth = torch.as_tensor(train[2],dtype=torch.float32)
    for seed in SEEDS:
        q, mem, base, scale = encode(train,seed,False)
        torch.manual_seed(seed)
        net = Modes(k)
        opt = torch.optim.Adam(net.parameters(), lr=.001)
        gen = torch.Generator().manual_seed(seed)
        for epoch in range(3):
            for idx in torch.randperm(len(q),generator=gen).split(512):
                pred, logits = net(q[idx],mem[idx],base[idx],scale)
                loss = wta(pred,logits,truth[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            assert torch.isfinite(loss)
            print(seed,epoch+1,"epochs complete",flush=True)
        torch.save(dict(state=net.state_dict(),seed=seed,digest=verified(),epochs=3,k=k),
                   OUT/f"{prefix}_{seed}.pt")
        replay(net,dev,seed,prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--k',type=int,choices=[1,4],default=4)
    main(parser.parse_args().k)
