"""Distill in trajectory space. The control sees only logged target positions."""
import sys
import numpy as np
import torch
from experiments.evaluate_multimodal import save
from experiments.train_ppo import OUT, SEEDS, Selector, verified
from src.models.lead_policy import LeadActorCritic

ALPHA = {"logged_mix": 0., "student": .75}
EPOCHS = 10


def blend(pred, prob):
    return (pred * prob[:, :, None, None]).sum(1)


def ade(plan, reference):
    return (plan - reference).norm(dim=-1).mean()


def objective(plan, teacher, truth, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError(alpha)
    if alpha == 0:
        return ade(plan, truth)
    return alpha * ade(plan, teacher) + (1 - alpha) * ade(plan, truth)


def low_speed_choice(pred, prob, speed):
    best = pred[torch.arange(len(pred)), prob.argmax(1)]
    return torch.where((speed < .5)[:, None, None], best, blend(pred, prob))


class Student(Selector):
    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        if mode not in ("greedy", "hybrid"):
            raise ValueError(mode)
        pred, prior, obs = self.encode_candidates(pose, raw, actors)
        dist, _ = self.model(obs, prior)
        if mode == "hybrid":
            speed = torch.from_numpy(np.linalg.norm(raw[:, 6:8], axis=1) / raw[:, 11])
            return low_speed_choice(pred, dist.probs, speed).numpy()
        return blend(pred, dist.probs).numpy()


def load_student(layers, drives, seed, method):
    p = torch.load(OUT / f"{method}_{seed}.pt", weights_only=True, map_location="cpu")
    assert (p["digest"], p["seed"], p["alpha"], p["epochs"]) == (verified(), seed, ALPHA[method], EPOCHS)
    model = LeadActorCritic(p["width"])
    model.load_state_dict(p["state"])
    return Student(layers, drives, seed, model.eval(), "ppo_v3")


def train(seed):
    assert seed in SEEDS
    torch.set_num_threads(3)
    pack = torch.load(OUT / f"distill_data_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["digest"], pack["seed"]) == (verified(), seed)
    with np.load(OUT / "ppo_train.npz") as z:
        np.testing.assert_array_equal(z["idx"], pack["idx"].numpy())
    x, prior, pred, teacher, truth = pack["data"]
    assert len(x) == 7 * len(pack["idx"])
    init = torch.load(OUT / f"reg05_{seed}.pt", weights_only=True, map_location="cpu")
    assert (init["digest"], init["seed"], init["bc_weight"]) == (verified(), seed, .5)
    rows = []
    for method, alpha in ALPHA.items():
        torch.manual_seed(seed)
        net = LeadActorCritic(x.size(-1))
        net.load_state_dict(init["state"])
        opt = torch.optim.Adam(net.parameters(), lr=.001)
        for epoch in range(1, EPOCHS + 1):
            for ids in torch.randperm(len(x)).split(256):
                dist, _ = net(x[ids], prior[ids])
                loss = objective(blend(pred[ids], dist.probs), teacher[ids], truth[ids], alpha)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                plan = blend(pred, net(x, prior)[0].probs)
                rows.append([method, seed, epoch, len(x), alpha, ade(plan, teacher).item(),
                             ade(plan, truth).item()])
        print(rows[-1], flush=True)
        torch.save(dict(seed=seed, digest=verified(), state=net.state_dict(), width=x.size(-1),
                        alpha=alpha, epochs=EPOCHS), OUT / f"{method}_{seed}.pt")
    save(f"distill_train_{seed}", "model seed epoch examples alpha teacher_ade logged_ade", rows)


if __name__ == "__main__":
    train(int(sys.argv[1]))
