"""CLI orchestration for round 5.7. Keep published caches read-only."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments import history57 as exp
from experiments.multicity_split import ROOT, split
from src.start_config import load_config, validate_name


def check_inputs(cfg, training, run, map_path):
    files = [ROOT / "split.json", exp.DIR / "h55_gate.npz"]
    if training:
        files.append(exp.DIR / "h57_train.npz")
    else:
        if not map_path:
            raise ValueError("Pass --map PATH or set BOSTON_MAP")
        files.extend([Path(map_path), ROOT / "dev/replay.npz"])
        for seed in cfg["seeds"]:
            files.extend([run / f"h57_{seed}.pt", exp.DIR / f"h56_base_{seed}.npz",
                          exp.DIR / f"h5_fusion_{seed}.pt", exp.DIR / f"h54_linear_{seed}.pt"])
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise ValueError("Missing inputs (see docs/start_cli.md):\n" + "\n".join(missing))
    plan = split()
    drives = set().union(*(plan[p] for p in exp.TRAIN))
    with np.load(exp.DIR / "h55_gate.npz") as gate:
        if (gate["split"].item() != exp.digest() or set(gate["drives"]) != drives
                or not drives.isdisjoint(plan["dev"])):
            raise ValueError("Gate or drive split mismatch")
        if training:
            with np.load(exp.DIR / "h57_train.npz") as data:
                if data["split"].item() != exp.digest() or not np.array_equal(data["drives"], gate["drives"]):
                    raise ValueError("Training data mismatch")
        return dict(gate)


def summarize(output, cfg):
    d = exp.load("dev")
    masks = exp.groups(d)
    truth = exp.logged_xy(d["times"], d["poses"], 4)
    with (output / "metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "variant", "clips", "ade_3s", *exp.METRICS,
                         "start_rate", "false_departure_rate"])
        for seed in cfg["seeds"]:
            for mode in cfg["variants"]:
                with np.load(output / f"h57_{mode}_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["T"], d["T"])
                    ade = np.linalg.norm(z["first"] - truth, axis=2).mean()
                    rates = [z["reaches_2m"][masks[k]].mean() for k in ("start", "hold")]
                    writer.writerow([seed, mode, len(z["T"]), ade, *(z[k].mean() for k in exp.METRICS), *rates])


def execute(cfg, stage, map_path=None, check=False, eval_name="dev"):
    training = stage == "train"
    run = Path("artifacts/runs") / cfg["run"]
    validate_name(eval_name)
    output = run if training else run / eval_name
    gate = check_inputs(cfg, training, run, map_path)
    if output.exists():
        flag = "--run" if training else "--eval-name"
        raise ValueError(f"{output} exists. Choose a fresh {flag}.")
    print(stage, cfg, "->", output, flush=True)
    if check:
        return
    torch.set_num_threads(cfg["threads"])
    output.mkdir(parents=True, exist_ok=False)
    meta = dict(config=cfg, split=exp.digest(), torch=str(torch.__version__), numpy=np.__version__)
    if not training:
        meta["map"] = str(Path(map_path).resolve())
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    for seed in cfg["seeds"]:
        if training:
            exp.fit(seed, gate, output=output, epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"])
            print("Saved", run / f"h57_{seed}.pt", flush=True)
        else:
            exp.evaluate(Path(map_path), seed, resume=True, checkpoint_dir=run, output=output,
                         variants=cfg["variants"])
    if not training:
        summarize(output, cfg)
        print("Saved", output / "metrics.csv")


def main(stage):
    parser = argparse.ArgumentParser(description=f"{stage.capitalize()} the Boston start expert")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", help="Override the shared run name")
    parser.add_argument("--seed", type=int, help="Select one configured seed")
    parser.add_argument("--check", action="store_true", help="Validate config and input files without running")
    if stage == "evaluate":
        parser.add_argument("--eval-name", default="dev", help="New output folder within this run")
        parser.add_argument("--map", default=os.getenv("BOSTON_MAP"), help="Boston map.gpkg")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config, stage, args.run, args.seed)
        execute(cfg, stage, getattr(args, "map", None), args.check, getattr(args, "eval_name", "dev"))
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
