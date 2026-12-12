"""Permutation-equivariant categorical PPO with a frozen logit prior."""
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,32),
                                   nn.Tanh(),nn.Linear(32,1))
        self.critic = nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,32),
                                    nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, obs, prior):
        logits = prior + self.actor(obs).squeeze(-1)
        value = self.critic(obs.mean(1)).squeeze(-1)
        return Categorical(logits=logits), value


def advantages(reward, value, gamma=.97, lam=.95):
    """Time-major independent episodes, zero bootstrap at the fixed horizon."""
    gae = torch.zeros_like(value[0])
    following = torch.zeros_like(gae)
    adv = torch.empty_like(value)
    for i in reversed(range(len(value))):
        gae = reward[i] + gamma*following - value[i] + gamma*lam*gae
        adv[i] = gae
        following = value[i]
    return adv, adv + value


def surrogate(ratio, adv, clip=.2):
    return torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv).mean()


def imitation_loss(net, demos, count, generator):
    x, prior, target = demos
    ids = torch.randint(len(target), (count,), generator=generator)
    dist, _ = net(x[ids], prior[ids])
    return -dist.log_prob(target[ids]).mean()


def update(net, optimizer, batch, reward, *, bc_weight=0., demos=None, generator=None):
    if bc_weight < 0 or (bc_weight and (demos is None or generator is None)):
        raise ValueError("Positive BC weights require demonstrations and a dedicated RNG")
    obs, prior, action, old_logp, val = [torch.stack(v) for v in zip(*batch)]
    adv, target = advantages(reward,val)
    adv = (adv-adv.mean())/adv.std().clamp_min(1e-6)
    obs, prior, action, old_logp, adv, target = [
        t.flatten(0,1) for t in (obs,prior,action,old_logp,adv,target)]
    logs = []
    for _ in range(4):
        for i in torch.randperm(len(obs)).split(256):
            dist, v = net(obs[i],prior[i])
            delta = dist.log_prob(action[i])-old_logp[i]
            ratio = delta.exp()
            value_loss = .5*(v-target[i]).square().mean()
            loss = -surrogate(ratio,adv[i]) + .5*value_loss - .01*dist.entropy().mean()
            if bc_weight:
                loss = loss + bc_weight * imitation_loss(net, demos, len(i), generator)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            logs.append([loss.item(),(ratio-1-delta).mean().item(),
                         ((ratio-1).abs()>.2).float().mean().item()])
    return torch.tensor(logs).mean(0).tolist()
