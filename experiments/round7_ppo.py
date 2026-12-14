"""Round 7b: PPO residual on the plan, trained in closed loop (docs/round7_plan.md).

    python -m experiments.round7_ppo train BOSTON_MAP SEED
    python -m experiments.round7_ppo stop BOSTON_MAP
    python -m experiments.round7_ppo dev MAP CITY SEED
    python -m experiments.round7_ppo report CITY

`train` rolls out on Boston training parts 0 to 2 with the executor recorded in
results/round7_executor.json and saves the final checkpoint. `stop` applies the stop rule on
training part 3 and writes results/round7_ppo_stop.json. `dev` and `report` run only after the
stop rule passed, and compare the residual with its executor on development data.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.history5 import TRAIN
from experiments.history55 import DIR, SEEDS, digest
from experiments.multicity_split import load
from experiments.round65_calibrate import data, policy, table
from experiments.round6_report import cohorts
from experiments.round7_mpc import CHOICE, METRICS, check_map, output as grid_output
from src.evaluation.replay import align, contacts, off_map, stats
from src.features.hdmap import match
from src.features.start import features
from src.models import mpc
from src.models.bicycle import DT
from src.models.ppo import advantages, surrogate
from src.simulation.executor import Pursuit, run_with

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO/"results"
STOP = RESULTS/"round7_ppo_stop.json"
PARTS, CHECK = TRAIN[:3], TRAIN[3]
SCALE, SHIFT = np.log(1.25), .5
OBS = 14 + 12 + 3 + 3
BATCHES, EPISODES, EPOCHS, MINIBATCH = 40, 512, 4, 256
LR, CLIP, ENTROPY, MAX_NORM, VALUE = 3e-4, .2, .001, .5, .5
ROWS = (("all", "mean_error"), ("all", "overlap"), ("all", "off_map"), ("hold", "reaches_2m"),
        ("near", "reaches_2m"), ("moving", "mean_error"), ("all", "final_error"), ("all", "progress"),
        ("all", "jerk_rms"))
RULES = (("primary", "all", "mean_error", "difference", "<", 0.), ("G1", "hold", "reaches_2m", "high", "<=", .015),
         ("G2", "all", "off_map", "difference", "<=", .005), ("G3", "all", "overlap", "difference", "<=", .005),
         ("G4", "near", "reaches_2m", "difference", ">=", -.02))


def mlp(out):
    return nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))


class Actor(nn.Module):
    """Gaussian in the pre-tanh space; starts at the identity residual."""

    def __init__(self):
        super().__init__()
        self.mean = mlp(2)
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        self.log_std = nn.Parameter(torch.full((2,), float(np.log(.1))))

    def forward(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())


def squash(u):
    """Pre-tanh action to speed scale in [0.8, 1.25] and lateral shift in [-0.5, 0.5] m."""
    u = np.asarray(u, float)
    return np.exp(SCALE*np.tanh(u[:, 0])), SHIFT*np.tanh(u[:, 1])


def apply(local, u):
    s, d = squash(u)
    out = np.array(local, dtype=float)
    out[:, :, 0] *= s[:, None]
    out[:, :, 1] += d[:, None]*np.arange(1, 7)[None]/6
    return out


def observe(state, raw, local, layers):
    _, geo, _, _ = match(state[:, :2], state[:, 2], *layers[:3])
    x = np.column_stack([features(raw), np.asarray(local, float).reshape(len(state), 12),
                         state[:, 3], state[:, 5], state[:, 4], geo[:, 1], geo[:, 2], geo[:, 3]])
    assert x.shape[1] == OBS and np.isfinite(x).all()
    return np.sign(x)*np.log1p(np.abs(x))


class Residual:
    """on_plan hook: observe, act on the plan, and record what was done."""

    def __init__(self, actor, layers, mode="sample", generator=None):
        assert mode in ("sample", "mean", "identity")
        self.actor, self.layers, self.mode, self.generator = actor, layers, mode, generator
        self.obs, self.actions, self.logp = [], [], []

    @torch.no_grad()
    def __call__(self, state, raw, local, tick):
        obs = torch.tensor(observe(state, raw, local, self.layers), dtype=torch.float32)
        if self.mode == "identity":
            u = torch.zeros(len(obs), 2)
        else:
            dist = self.actor(obs)
            u = dist.mean if self.mode == "mean" else dist.mean + dist.stddev*torch.randn(
                dist.mean.shape, generator=self.generator)
            self.logp.append(dist.log_prob(u).sum(-1))
        self.obs.append(obs)
        self.actions.append(u)
        return apply(local, u.double().numpy())


def progress_term(disp, ref):
    length = np.linalg.norm(ref, axis=2)
    return ((disp*ref).sum(2)/np.maximum(length, .1)).clip(-1, length)


def rewards(trace, d, rings):
    """Per half-second reward of the plan, (12, n). Logged motion is used only here."""
    pose = align(trace, d["times"][:, 4:])
    truth = d["poses"][:, 4:, :2]
    hit = contacts(pose, d["boxes"], d["offsets"])[:, 1:].reshape(-1, 12, 5).any(2)
    out = off_map(pose, rings)[:, 1:].reshape(-1, 12, 5).any(2)
    err = np.linalg.norm(pose[:, 1:, :2]-truth[:, 1:], axis=2).reshape(-1, 12, 5).mean(2)
    jerk = abs(np.diff(trace[:, :, 5], axis=1)/DT).reshape(-1, 12, 5).mean(2)
    progress = progress_term(np.diff(pose[:, ::5, :2], axis=1), np.diff(truth[:, ::5], axis=1))
    r = -.2*np.minimum(err, 8) - 2*hit - out + .05*progress - .01*jerk
    return r.T


def pool(parts):
    """Concatenate replay parts, rebasing box offsets."""
    items = [load(p) for p in parts]
    out = {k: np.concatenate([x[k] for x in items]) for k in ("poses", "times", "T", "parent")}
    out["boxes"] = np.concatenate([x["boxes"] for x in items])
    base = np.cumsum([0] + [len(x["boxes"]) for x in items[:-1]])
    out["offsets"] = np.concatenate([items[0]["offsets"][:1]] + [x["offsets"][1:]+b for x, b in zip(items, base)])
    return out


def take(d, ids):
    starts, ends = d["offsets"][65*ids], d["offsets"][65*(ids+1)]
    counts = np.diff(d["offsets"]).reshape(-1, 65)[ids].ravel()
    return dict(poses=d["poses"][ids], times=d["times"][ids], T=d["T"][ids], parent=d["parent"][ids],
                boxes=np.concatenate([d["boxes"][a:b] for a, b in zip(starts, ends)]),
                offsets=np.r_[0, counts.cumsum()])


def chosen_executor():
    record = json.loads(CHOICE.read_text(encoding="utf-8"))
    return record["executor"], record["config"], record["chosen"] or "R0"


def make_executor(area, d):
    kind, config, _ = chosen_executor()
    if kind == "pursuit":
        return Pursuit()
    return mpc.MPC(area, mpc.Traffic(d["boxes"], d["offsets"], d["times"]), config["contact"], config["map"],
                   config["margin"])


def rollout(p, area, d, hook):
    p.variant, p.active, p.world, p.weights = "switch", [], [], []
    rings = list(p.layers[1].values()) + p.layers[2]
    trace = run_with(p, make_executor(area, d), d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"],
                     on_plan=hook)
    return trace, rings


def checkpoint(seed):
    return DIR/f"r7_ppo_{seed}.pt"


def train(map_path, seed):
    assert seed in SEEDS
    check_map(map_path, "boston")
    if checkpoint(seed).exists():
        raise SystemExit(f"{checkpoint(seed).name} exists; training runs once")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    full = pool(PARTS)
    p = policy(seed, map_path, "calibrated")
    area = mpc.Drivable(list(p.layers[1].values()) + p.layers[2]) if chosen_executor()[0] == "mpc" else None
    actor, critic = Actor(), mlp(1)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=LR)
    log = []
    for batch in range(BATCHES):
        start = time.time()
        d = take(full, np.sort(rng.choice(len(full["T"]), EPISODES, replace=False)))
        hook = Residual(actor, p.layers, "sample", gen)
        trace, rings = rollout(p, area, d, hook)
        reward = torch.tensor(rewards(trace, d, rings), dtype=torch.float32)
        obs, act, old = torch.stack(hook.obs), torch.stack(hook.actions), torch.stack(hook.logp)
        with torch.no_grad():
            value = critic(obs).squeeze(-1)
        adv, target = advantages(reward, value)
        adv = (adv-adv.mean())/adv.std().clamp_min(1e-6)
        obs, act, old, adv, target = (t.flatten(0, 1) for t in (obs, act, old, adv, target))
        kl, clipped = [], []
        for _ in range(EPOCHS):
            for i in torch.randperm(len(obs), generator=gen).split(MINIBATCH):
                dist = actor(obs[i])
                logp = dist.log_prob(act[i]).sum(-1)
                ratio = (logp-old[i]).exp()
                loss = (-surrogate(ratio, adv[i], CLIP) + VALUE*(critic(obs[i]).squeeze(-1)-target[i]).square().mean()
                        - ENTROPY*dist.entropy().sum(-1).mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], MAX_NORM)
                opt.step()
                kl.append(float((old[i]-logp).detach().mean()))
                clipped.append(float(((ratio.detach()-1).abs() > CLIP).float().mean()))
        row = dict(seed=seed, batch=batch, mean_return=float(reward.sum(0).mean()),
                   mean_scale=float(np.mean(squash(act.numpy())[0])), mean_shift=float(np.mean(squash(act.numpy())[1])),
                   std_scale=float(actor.log_std[0].exp()), std_shift=float(actor.log_std[1].exp()),
                   approx_kl=float(np.mean(kl)), clip_fraction=float(np.mean(clipped)), seconds=time.time()-start)
        log.append(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), seed=seed, split=digest(),
                    executor=chosen_executor()[2], log=log), checkpoint(seed))
    print("saved", checkpoint(seed).name, flush=True)


def load_actor(seed):
    pack = torch.load(checkpoint(seed), map_location="cpu", weights_only=False)
    if pack["split"] != digest() or pack["seed"] != seed or pack["executor"] != chosen_executor()[2]:
        raise SystemExit(f"{checkpoint(seed).name} does not match the split, seed or executor")
    actor = Actor()
    actor.load_state_dict(pack["actor"])
    actor.eval()
    return actor


def stop(map_path):
    check_map(map_path, "boston")
    d = load(CHECK)
    out = {}
    for seed in SEEDS:
        actor = load_actor(seed)
        p = policy(seed, map_path, "calibrated")
        area = mpc.Drivable(list(p.layers[1].values()) + p.layers[2]) if chosen_executor()[0] == "mpc" else None
        returns = {}
        for mode in ("identity", "mean"):
            trace, rings = rollout(p, area, d, Residual(actor, p.layers, mode))
            returns[mode] = float(rewards(trace, d, rings).sum(0).mean())
        out[str(seed)] = dict(identity=returns["identity"], final=returns["mean"],
                              higher=returns["mean"] > returns["identity"])
        print(seed, out[str(seed)], flush=True)
    record = dict(plan="docs/round7_plan.md", part=CHECK, episodes=len(d["T"]), seeds=out,
                  verdict="continue" if sum(v["higher"] for v in out.values()) >= 2 else "stop")
    if STOP.exists() and json.loads(STOP.read_text(encoding="utf-8")) != record:
        raise SystemExit("A different stop record exists")
    STOP.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("verdict:", record["verdict"])


def passed():
    if json.loads(STOP.read_text(encoding="utf-8"))["verdict"] != "continue":
        raise SystemExit("7b stopped at its stop rule; no development replay")


def evaluate(map_path, city, seed):
    passed()
    check_map(map_path, city)
    dest = grid_output(city, "ppo", seed)
    if dest.exists():
        print(city, seed, "already complete", flush=True)
        return
    d = data(city)
    p = policy(seed, map_path, "calibrated")
    assert set(p.gate["drives"]).isdisjoint(d["parent"])
    area = mpc.Drivable(list(p.layers[1].values()) + p.layers[2]) if chosen_executor()[0] == "mpc" else None
    hook = Residual(load_actor(seed), p.layers, "mean")
    start = time.time()
    trace, rings = rollout(p, area, d, hook)
    values = stats(trace, d, rings)
    np.savez(dest, seed=seed, name="ppo", city=city, split=digest(), T=d["T"], parent=d["parent"],
             seconds=time.time()-start, actions=torch.stack(hook.actions, 1).numpy(),
             **{k: values[k] for k in METRICS})
    print(city, seed, "ppo mean error", round(float(values["mean_error"].mean()), 5), flush=True)


def report(city):
    passed()
    base = chosen_executor()[2]
    d = data(city)
    g = cohorts(d)
    runs = {}
    for seed in SEEDS:
        for name in (base, "ppo"):
            with np.load(grid_output(city, name, seed)) as z:
                assert (int(z["seed"]), z["split"].item()) == (seed, digest())
                np.testing.assert_array_equal(z["T"], d["T"])
                runs[name, seed] = {k: z[k].astype(float) for k in METRICS}
    rows = table(d, g, runs, ROWS, (base, "ppo"))
    with (RESULTS/f"round7_ppo_{city}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seeds", "cohort", "metric", "clips", "drives", "executor", "ppo", "difference", "low", "high",
                    "drives_lower", "drives_tied", "drives_higher"])
        w.writerows([r[0].replace(" ", "_"), *r[1:5], *(f"{v:.6f}" for v in r[5:10]), *r[10:]] for r in rows)
    for r in rows:
        print(*r[:5], *(f"{v:+.4f}" if isinstance(v, float) else v for v in r[5:]), sep=" | ")


if __name__ == "__main__":
    torch.set_num_threads(2)
    command = sys.argv[1]
    if command == "train":
        train(Path(sys.argv[2]), int(sys.argv[3]))
    elif command == "stop":
        stop(Path(sys.argv[2]))
    elif command == "dev":
        evaluate(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif command == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command {command!r}")
