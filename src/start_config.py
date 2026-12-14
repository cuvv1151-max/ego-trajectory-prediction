"""Strict YAML settings for the Boston start experiment."""
import math
from pathlib import Path
import re

import yaml


def load_config(path, stage, run=None, seed=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    train = stage == "train"
    keys = {"run", "threads", "seeds"} | ({"epochs", "batch_size", "lr"} if train else {"variants"})
    if not isinstance(cfg, dict) or set(cfg) != keys:
        raise ValueError(f"{stage} requires exactly these keys: {sorted(keys)}")
    if run is not None:
        cfg["run"] = run
    validate_name(cfg["run"])
    for name in (("threads", "epochs", "batch_size") if train else ("threads",)):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds) or not set(seeds) <= {17, 37, 73}):
        raise ValueError("seeds must be a nonempty unique selection from 17, 37, 73")
    if seed is not None:
        if seed not in seeds:
            raise ValueError("--seed must appear in the configuration")
        cfg["seeds"] = [seed]
    if train:
        lr = cfg["lr"]
        if type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite")
    else:
        modes = cfg["variants"]
        if (not isinstance(modes, list) or not modes
                or any(m not in ("mean", "expert", "weighted") for m in modes)
                or len(set(modes)) != len(modes)):
            raise ValueError("variants must be a unique selection from mean, expert, weighted")
    return cfg


def validate_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError("Name must be a simple name containing letters, digits, '-' or '_'")
