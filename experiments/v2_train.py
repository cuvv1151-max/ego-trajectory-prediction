"""P1: train the imitation planner on Boston training parts (docs/v2_dev.md).

    python -m experiments.v2_train VARIANT SEED

VARIANT is route or free (the on-route flag zeroed). Trains on train0 to train2 and keeps the
epoch with the lowest ADE on train3; development sets are not touched. Needs
artifacts/v2/samples_train{0..3}.npz and artifacts/v2/segments_boston.npz (experiments/v2_cache.py).
Runs on a CUDA GPU when one is present, otherwise on the CPU. Only NumPy, SciPy and PyTorch are
needed, so it runs on a training server without maps, logs or v1 models.
Writes artifacts/v2/p1_{VARIANT}_{SEED}.pt, never overwriting, and results/v2_p1_train_{VARIANT}_{SEED}.json.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.models.v2_planner import (RegressionPlanner, batch, batches, displacement, resident, segment_table,
                                   take, token_count)

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO/"artifacts"/"v2"

VARIANTS = ("route", "free")
SEEDS = (17, 37, 73)
TRAIN, VALIDATION = ("train0", "train1", "train2"), "train3"
# The learning rate follows a cosine from lr to zero over all epochs. A CPU pilot with a constant
# rate swung by up to 0.1 m in train3 ADE from epoch to epoch (docs/v2_dev.md).
CONFIG = dict(width=128, layers=3, heads=4, dropout=.1, batch=256, lr=3e-4, weight_decay=1e-4,
              epochs=30, patience=5, clip=1., schedule="cosine")


def load_samples(names, sha):
    parts = []
    for name in names:
        with np.load(FOLDER/f"samples_{name}.npz") as z:
            if str(z["segments_sha256"]) != sha:
                raise SystemExit(f"samples_{name}.npz was built with another lane segment table")
            parts.append({k: z[k] for k in ("ego", "times", "speed", "agents", "agent_mask", "segments",
                                            "lane_flags", "pose", "target")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def evaluate(model, samples, table, route, size=1024, tensors=None):
    if tensors is None:
        ade, fde = predict_errors(model, samples, table, route, size)
        return float(ade.mean()), float(fde.mean())
    model.eval()
    order = torch.as_tensor(np.argsort(token_count(samples), kind="stable"), device=tensors["target"].device)
    ade = fde = 0.
    with torch.no_grad():
        for start in range(0, len(order), size):
            b, target = take(tensors, order[start:start + size])
            a, f = displacement(model(b), target)
            ade, fde = ade + float(a.sum()), fde + float(f.sum())
    return ade/len(order), fde/len(order)


def predict(model, samples, table, route, size=1024):
    """Plans for every sample, in sample order; rows are grouped by token count for speed."""
    model.eval()
    device = next(model.parameters()).device
    order = np.argsort(token_count(samples), kind="stable")
    out = np.zeros(samples["target"].shape, np.float32)
    with torch.no_grad():
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            b = {k: v.to(device) for k, v in batch(samples, rows, table, route).items()}
            out[rows] = model(b).cpu().numpy()
    return out


def predict_errors(model, samples, table, route, size=1024):
    dist = np.linalg.norm(predict(model, samples, table, route, size) - samples["target"], axis=-1)
    return dist.mean(1), dist[:, -1]


def train(training, validation, table, variant, seed, config=CONFIG, log=print, device="cpu", resident_batches=None):
    """Returns the best state (on the CPU), its epoch and the per-epoch history.

    resident_batches keeps every sample as tensors on the device and slices batches there. It is
    on by default on a GPU; tests switch it on for the CPU to show both paths train alike."""
    device = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    route = variant == "route"
    model = RegressionPlanner(config["width"], config["layers"], config["heads"], config["dropout"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), config["lr"], weight_decay=config["weight_decay"])
    target = torch.from_numpy(training["target"])
    count = token_count(training)
    steps = config["epochs"]*len(batches(np.random.default_rng(0), count, config["batch"]))
    schedule = (torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
                if config.get("schedule") == "cosine" else None)
    on_gpu = device.type == "cuda" if resident_batches is None else resident_batches
    if on_gpu:
        train_tensors = resident(training, table, route, device)
        val_tensors = resident(validation, table, route, device)
    best, best_epoch, best_ade, history, waited = None, -1, float("inf"), [], 0
    for epoch in range(config["epochs"]):
        start = time.time()
        model.train()
        losses = []
        for rows in batches(rng, count, config["batch"]):
            if on_gpu:
                b, goal = take(train_tensors, torch.as_tensor(rows, device=device))
            else:
                b, goal = batch(training, rows, table, route), target[rows]
            ade, _ = displacement(model(b), goal)
            loss = ade.mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
            optimiser.step()
            if schedule is not None:
                schedule.step()
            losses.append(loss.item())
        val_ade, val_fde = evaluate(model, validation, table, route, tensors=val_tensors if on_gpu else None)
        history.append(dict(epoch=epoch, train_ade=round(float(np.mean(losses)), 4), val_ade=round(val_ade, 4),
                            val_fde=round(val_fde, 4), seconds=round(time.time() - start, 1)))
        log(f"{variant} {seed} epoch {epoch}: train ADE {np.mean(losses):.3f}, train3 ADE {val_ade:.3f} "
            f"FDE {val_fde:.3f} ({time.time() - start:.0f} s)")
        if val_ade < best_ade:
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch, best_ade, waited = epoch, val_ade, 0
        else:
            waited += 1
            if waited >= config["patience"]:
                break
    return best, best_epoch, history


def main(variant, seed):
    seed = int(seed)
    if variant not in VARIANTS or seed not in SEEDS:
        raise SystemExit(f"VARIANT must be one of {VARIANTS} and SEED one of {SEEDS}")
    out = FOLDER/f"p1_{variant}_{seed}.pt"
    if out.exists():
        raise SystemExit(f"{out.name} exists; P1 models are never overwritten")
    threads = min(8, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else f"CPU, {threads} threads"
    table = segment_table(FOLDER/"segments_boston.npz")
    training, validation = load_samples(TRAIN, table.sha256), load_samples((VALIDATION,), table.sha256)
    print(f"{len(training['target'])} training and {len(validation['target'])} validation samples, "
          f"{hardware}", flush=True)
    start = time.time()
    state, epoch, history = train(training, validation, table, variant, seed,
                                  log=lambda line: print(line, flush=True), device=device)
    torch.save(dict(state=state, config=CONFIG, variant=variant, seed=seed, epoch=epoch,
                    segments_sha256=table.sha256, train=TRAIN, validation=VALIDATION), out)
    parameters = sum(v.numel() for v in state.values())
    record = dict(variant=variant, seed=seed, hardware=hardware, torch=torch.__version__,
                  python=platform.python_version(), parameters=int(parameters), best_epoch=epoch,
                  minutes=round((time.time() - start)/60, 1), samples=dict(train=len(training["target"]),
                  validation=len(validation["target"])), config=CONFIG, history=history)
    path = REPO/"results"/f"v2_p1_train_{variant}_{seed}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("best epoch", epoch, "| wrote", out.relative_to(REPO), "and", path.relative_to(REPO))


if __name__ == "__main__":
    main(*sys.argv[1:])
