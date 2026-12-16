"""P1: train the imitation planner on Boston training parts (docs/v2_dev.md).

    python -m experiments.v2_train VARIANT SEED

VARIANT is route or free (the on-route flag zeroed). Trains on train0 to train2 and keeps the
epoch with the lowest ADE on train3; development sets are not touched. Needs
artifacts/v2/samples_train{0..3}.npz and artifacts/v2/segments_boston.npz (experiments/v2_cache.py).
Writes artifacts/v2/p1_{VARIANT}_{SEED}.pt, never overwriting, and results/v2_p1_train_{VARIANT}_{SEED}.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch

from experiments.v2_data import FOLDER, REPO
from src.models.v2_planner import RegressionPlanner, batch, batches, displacement, segment_table, token_count

VARIANTS = ("route", "free")
SEEDS = (17, 37, 73)
TRAIN, VALIDATION = ("train0", "train1", "train2"), "train3"
CONFIG = dict(width=128, layers=3, heads=4, dropout=.1, batch=256, lr=3e-4, weight_decay=1e-4,
              epochs=30, patience=5, clip=1.)


def load_samples(names, sha):
    parts = []
    for name in names:
        with np.load(FOLDER/f"samples_{name}.npz") as z:
            if str(z["segments_sha256"]) != sha:
                raise SystemExit(f"samples_{name}.npz was built with another lane segment table")
            parts.append({k: z[k] for k in ("ego", "times", "speed", "agents", "agent_mask", "segments",
                                            "lane_flags", "pose", "target")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def evaluate(model, samples, table, route, size=1024):
    ade, fde = predict_errors(model, samples, table, route, size)
    return float(ade.mean()), float(fde.mean())


def predict(model, samples, table, route, size=1024):
    """Plans for every sample, in sample order; rows are grouped by token count for speed."""
    model.eval()
    order = np.argsort(token_count(samples), kind="stable")
    out = np.zeros(samples["target"].shape, np.float32)
    with torch.no_grad():
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            out[rows] = model(batch(samples, rows, table, route)).numpy()
    return out


def predict_errors(model, samples, table, route, size=1024):
    dist = np.linalg.norm(predict(model, samples, table, route, size) - samples["target"], axis=-1)
    return dist.mean(1), dist[:, -1]


def train(training, validation, table, variant, seed, config=CONFIG, log=print):
    """Returns the best state, its epoch and the per-epoch history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    route = variant == "route"
    model = RegressionPlanner(config["width"], config["layers"], config["heads"], config["dropout"])
    optimiser = torch.optim.AdamW(model.parameters(), config["lr"], weight_decay=config["weight_decay"])
    target = torch.from_numpy(training["target"])
    count = token_count(training)
    best, best_epoch, best_ade, history, waited = None, -1, float("inf"), [], 0
    for epoch in range(config["epochs"]):
        start = time.time()
        model.train()
        losses = []
        for rows in batches(rng, count, config["batch"]):
            ade, _ = displacement(model(batch(training, rows, table, route)), target[rows])
            loss = ade.mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
            optimiser.step()
            losses.append(loss.item())
        val_ade, val_fde = evaluate(model, validation, table, route)
        history.append(dict(epoch=epoch, train_ade=round(float(np.mean(losses)), 4), val_ade=round(val_ade, 4),
                            val_fde=round(val_fde, 4), seconds=round(time.time() - start, 1)))
        log(f"{variant} {seed} epoch {epoch}: train ADE {np.mean(losses):.3f}, train3 ADE {val_ade:.3f} "
            f"FDE {val_fde:.3f} ({time.time() - start:.0f} s)")
        if val_ade < best_ade:
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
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
    table = segment_table(FOLDER/"segments_boston.npz")
    training, validation = load_samples(TRAIN, table.sha256), load_samples((VALIDATION,), table.sha256)
    print(f"{len(training['target'])} training and {len(validation['target'])} validation samples, "
          f"{threads} threads", flush=True)
    start = time.time()
    state, epoch, history = train(training, validation, table, variant, seed,
                                  log=lambda line: print(line, flush=True))
    torch.save(dict(state=state, config=CONFIG, variant=variant, seed=seed, epoch=epoch,
                    segments_sha256=table.sha256, train=TRAIN, validation=VALIDATION), out)
    parameters = sum(v.numel() for v in state.values())
    record = dict(variant=variant, seed=seed, threads=threads, parameters=int(parameters), best_epoch=epoch,
                  minutes=round((time.time() - start)/60, 1), samples=dict(train=len(training["target"]),
                  validation=len(validation["target"])), config=CONFIG, history=history)
    path = REPO/"results"/f"v2_p1_train_{variant}_{seed}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("best epoch", epoch, "| wrote", out.relative_to(REPO), "and", path.relative_to(REPO))


if __name__ == "__main__":
    main(*sys.argv[1:])
