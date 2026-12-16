"""P2: train planners on new data recipes and with a diffusion head (docs/v2_dev.md, P2 plan).

    python -m experiments.v2_p2_train MODEL SEED
    python -m experiments.v2_p2_train check

MODEL is one of
- A1, A2, A3: the P1 regression head, route variant, on data recipe A1, A2 or A3 (P2a);
- D_route, D_free: the diffusion head, route or route-free, on the recipe P2a chose
  (results/v2_p2a_choice.json, written by experiments/v2_p2_dev.py choose-data). Refused without it.
SEED is 17, 37 or 73. Recipes:
- A0: Boston train0-2 (the P1 route models; not trained here);
- A1: A0 with mirroring;
- A2: Boston train0-2 and Pittsburgh pit0-2;
- A3: A2 with mirroring.
Mirroring reflects each drawn training sample across the ego's heading with probability 0.5
(src/models/v2_planner.py, mirror). The epoch is chosen on train3, plus pit3 when Pittsburgh is
in the recipe, never mirrored: by ADE for the regression head, and by denoising loss on fixed
draws for the diffusion head.

`check` trains each head for one epoch on 2,048 Boston samples on this machine's device and
writes nothing; run it once on a new training server.
Needs artifacts/v2/samples_{train0..3,pit0..3}.npz and segments_{boston,pittsburgh}.npz. Runs on a
CUDA GPU when one is present. Writes artifacts/v2/p2_{MODEL}_{SEED}.pt, never overwriting, and
results/v2_p2_train_{MODEL}_{SEED}.json.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.v2_train import CONFIG as REGRESSION, SEEDS
from src.models.v2_diffusion import DiffusionPlanner, choose, sample_rows
from src.models.v2_planner import (RegressionPlanner, batch, batches, displacement, merge_tables, mirror,
                                   predict, resident, segment_table, take, token_count)

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO/"artifacts"/"v2"
CHOICE = REPO/"results"/"v2_p2a_choice.json"

RECIPES = dict(A0=dict(pittsburgh=False, mirror=False), A1=dict(pittsburgh=False, mirror=True),
               A2=dict(pittsburgh=True, mirror=False), A3=dict(pittsburgh=True, mirror=True))
MODELS = dict(A1=("regression", "route"), A2=("regression", "route"), A3=("regression", "route"),
              D_route=("diffusion", "route"), D_free=("diffusion", "free"))
DIFFUSION = dict(width=128, layers=3, heads=4, dropout=.1, denoiser_layers=2, batch=256, lr=3e-4,
                 weight_decay=1e-4, epochs=60, patience=10, clip=1., schedule="cosine")
SAMPLES = (1, 16)  # D1 and D16: one sample, or the medoid of sixteen
FIELDS = ("ego", "times", "speed", "agents", "agent_mask", "segments", "lane_flags", "pose", "target")


def parts(recipe):
    pittsburgh = RECIPES[recipe]["pittsburgh"]
    training = ("train0", "train1", "train2") + (("pit0", "pit1", "pit2") if pittsburgh else ())
    return training, ("train3",) + (("pit3",) if pittsburgh else ())


def place(name):
    return "pittsburgh" if name.startswith("pit") else "boston"


def load_pool(recipe, folder=FOLDER):
    """Training and validation samples of a recipe, with one merged lane segment table."""
    training, validation = parts(recipe)
    cities = list(dict.fromkeys(place(n) for n in training + validation))
    table, offsets = merge_tables({c: segment_table(folder/f"segments_{c}.npz") for c in cities})

    def read(names):
        out = []
        for name in names:
            with np.load(folder/f"samples_{name}.npz") as z:
                if str(z["segments_sha256"]) != table.sha256[place(name)]:
                    raise SystemExit(f"samples_{name}.npz was built with another lane segment table")
                part = {k: z[k] for k in FIELDS}
            segments = part["segments"]
            part["segments"] = np.where(segments >= 0, segments + offsets[place(name)], -1).astype(np.int32)
            out.append(part)
        return {k: np.concatenate([p[k] for p in out]) for k in FIELDS}
    return read(training), read(validation), table


def fixed_draws(n, seed=0):
    """Noise levels and noise for validating a diffusion model, the same at every epoch."""
    rng = np.random.default_rng(seed)
    return rng.random(n).astype(np.float32), rng.standard_normal((n, 6, 2)).astype(np.float32)


def validate(model, head, samples, table, route, tensors=None, draws=None, size=1024):
    """Regression: (ADE, FDE). Diffusion: (denoising loss, None)."""
    model.eval()
    order = np.argsort(token_count(samples), kind="stable")
    device = next(model.parameters()).device
    total = [0., 0.]
    with torch.no_grad():
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            if tensors is not None:
                b, target = take(tensors, torch.as_tensor(rows, device=device))
            else:
                b = {k: v.to(device) for k, v in batch(samples, rows, table, route).items()}
                target = torch.from_numpy(samples["target"][rows]).to(device)
            if head == "regression":
                a, f = displacement(model(b), target)
                total[0], total[1] = total[0] + float(a.sum()), total[1] + float(f.sum())
            else:
                level, noise = (torch.from_numpy(x[rows]).to(device) for x in draws)
                total[0] += float(model.loss(b, target, level, noise).sum())
    return total[0]/len(order), (total[1]/len(order) if head == "regression" else None)


def fit(training, validation, table, head, variant, use_mirror, seed, config, log=print, device="cpu",
        resident_batches=None):
    """Returns the best state (on the CPU), its epoch and the per-epoch history.

    Mirror flips come from the same NumPy generator on every device, and resident_batches only
    changes where batches are sliced, so both paths train alike (tests/test_v2_p2_train.py)."""
    device = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    route = variant == "route"
    if head == "regression":
        model = RegressionPlanner(config["width"], config["layers"], config["heads"], config["dropout"])
    else:
        model = DiffusionPlanner(config["width"], config["layers"], config["heads"], config["dropout"],
                                 config["denoiser_layers"])
        targets = training["target"]
        model.set_scale(np.concatenate([targets, targets*np.float32([1, -1])]) if use_mirror else targets)
    model = model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), config["lr"], weight_decay=config["weight_decay"])
    count = token_count(training)
    steps = config["epochs"]*len(batches(np.random.default_rng(0), count, config["batch"]))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps) if config.get("schedule") == "cosine" else None
    on_device = device.type == "cuda" if resident_batches is None else resident_batches
    train_tensors = resident(training, table, route, device) if on_device else None
    val_tensors = resident(validation, table, route, device) if on_device else None
    draws = fixed_draws(len(validation["target"])) if head == "diffusion" else None
    target = torch.from_numpy(training["target"])
    best, best_epoch, best_score, history, waited = None, -1, float("inf"), [], 0
    for epoch in range(config["epochs"]):
        start = time.time()
        model.train()
        losses = []
        for rows in batches(rng, count, config["batch"]):
            if on_device:
                b, goal = take(train_tensors, torch.as_tensor(rows, device=device))
            else:
                b = {k: v.to(device) for k, v in batch(training, rows, table, route).items()}
                goal = target[rows].to(device)
            if use_mirror:
                b, goal = mirror(b, goal, torch.from_numpy(rng.random(len(rows)) < .5).to(device))
            loss = displacement(model(b), goal)[0].mean() if head == "regression" else model.loss(b, goal).mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
            optimiser.step()
            if schedule is not None:
                schedule.step()
            losses.append(loss.item())
        score, fde = validate(model, head, validation, table, route, val_tensors, draws)
        row = dict(epoch=epoch, train_loss=round(float(np.mean(losses)), 4), seconds=round(time.time() - start, 1))
        row.update(dict(val_ade=round(score, 4), val_fde=round(fde, 4)) if head == "regression" else
                   dict(val_loss=round(score, 5)))
        history.append(row)
        log(f"{head} {variant} {seed} epoch {epoch}: train {np.mean(losses):.4f}, validation "
            f"{score:.4f}{f' FDE {fde:.3f}' if fde is not None else ''} ({time.time() - start:.0f} s)")
        if score < best_score:
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch, best_score, waited = epoch, score, 0
        else:
            waited += 1
            if waited >= config["patience"]:
                break
    return best, best_epoch, history


def plan_errors(model, head, samples, table, route, seed):
    """Validation ADE and FDE of the plans a replay would use; for diffusion, for D1 and D16 and
    the best of sixteen samples (how close the closest sample comes)."""
    target = samples["target"]

    def errors(plan):
        dist = np.linalg.norm(plan - target, axis=-1)
        return dict(ade=round(float(dist.mean()), 4), fde=round(float(dist[:, -1].mean()), 4))
    if head == "regression":
        return dict(plan=errors(predict(model, samples, table, route)))
    keys = [(seed, i, 0) for i in range(len(target))]
    many = sample_rows(model, samples, table, route, keys, max(SAMPLES))
    out = {f"D{k}": errors(choose(many[:, :k])) for k in SAMPLES}
    best = np.linalg.norm(many - target[:, None], axis=-1).mean(-1).min(1)
    out["best_of_16_ade"] = round(float(best.mean()), 4)
    return out


def recipe_for(name):
    if MODELS[name][0] == "regression":
        return name
    if not CHOICE.exists():
        raise SystemExit(f"{CHOICE.name} is missing: P2a chooses the recipe for the diffusion head first")
    return json.loads(CHOICE.read_text())["chosen"]


def main(name, seed):
    seed = int(seed)
    if name not in MODELS or seed not in SEEDS:
        raise SystemExit(f"MODEL must be one of {tuple(MODELS)} and SEED one of {SEEDS}")
    out = FOLDER/f"p2_{name}_{seed}.pt"
    if out.exists():
        raise SystemExit(f"{out.name} exists; P2 models are never overwritten")
    head, variant = MODELS[name]
    recipe = recipe_for(name)
    config = REGRESSION if head == "regression" else DIFFUSION
    threads = min(8, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else f"CPU, {threads} threads"
    training, validation, table = load_pool(recipe)
    train_parts, val_parts = parts(recipe)
    print(f"{name} on recipe {recipe}: {len(training['target'])} training and {len(validation['target'])} "
          f"validation samples, {hardware}", flush=True)
    start = time.time()
    state, epoch, history = fit(training, validation, table, head, variant, RECIPES[recipe]["mirror"], seed,
                                config, log=lambda line: print(line, flush=True), device=device)
    model = (RegressionPlanner(config["width"], config["layers"], config["heads"], config["dropout"])
             if head == "regression" else
             DiffusionPlanner(config["width"], config["layers"], config["heads"], config["dropout"],
                              config["denoiser_layers"]))
    model.load_state_dict(state)
    model = model.to(device)
    errors = plan_errors(model, head, validation, table, variant == "route", seed)
    torch.save(dict(state=state, config=config, head=head, variant=variant, recipe=recipe, seed=seed, epoch=epoch,
                    mirror=RECIPES[recipe]["mirror"], segments_sha256=table.sha256, train=train_parts,
                    validation=val_parts), out)
    record = dict(model=name, head=head, variant=variant, recipe=recipe, seed=seed, hardware=hardware,
                  torch=torch.__version__, python=platform.python_version(),
                  parameters=int(sum(v.numel() for v in model.parameters())), best_epoch=epoch,
                  minutes=round((time.time() - start)/60, 1), train=list(train_parts), validation=list(val_parts),
                  samples=dict(train=len(training["target"]), validation=len(validation["target"])),
                  validation_plans=errors, config=config, history=history)
    path = REPO/"results"/f"v2_p2_train_{name}_{seed}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("best epoch", epoch, "| validation plans", errors, "| wrote", out.relative_to(REPO), "and",
          path.relative_to(REPO), flush=True)


def check():
    """One short epoch of each head on this device, to catch setup problems before real runs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    training, validation, table = load_pool("A0")
    rng = np.random.default_rng(0)
    small = {k: v[rng.choice(len(v), 2048, replace=False)] for k, v in training.items()}
    held = {k: v[:256] for k, v in validation.items()}
    for head, config in (("regression", REGRESSION), ("diffusion", DIFFUSION)):
        start = time.time()
        state, _, history = fit(small, held, table, head, "route", True, 17, dict(config, epochs=1), device=device)
        model = (RegressionPlanner(config["width"], config["layers"], config["heads"], config["dropout"])
                 if head == "regression" else
                 DiffusionPlanner(config["width"], config["layers"], config["heads"], config["dropout"],
                                  config["denoiser_layers"]))
        model.load_state_dict(state)
        errors = plan_errors(model.to(device), head, held, table, True, 17)
        print(f"check {head} on {device}: {history[0]} | plans {errors} | {time.time() - start:.1f} s", flush=True)
    print("check passed; nothing was written")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        main(*sys.argv[1:])
