"""Route-conditioned diffusion with three vehicle history encoders."""
import argparse
import functools
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from types import FunctionType

import numpy as np
import torch

from experiments import v2_p2_train as p2
from v3.prepare import OUT, ROOT, PARTS, MANIFEST, digest, verify
from v3.temporal import TemporalDiffusion

MODES = ("flat", "mean", "attention")
JOBS = [(m,s) for s in p2.SEEDS for m in MODES]


def factory(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return p2.DiffusionPlanner if mode == "flat" else functools.partial(TemporalDiffusion, mode)


def fit(mode, seed, pool, config, device):
    # Keep the published v2 loop and its defaults. Only the model constructor changes.
    fn = p2.fit
    loop = FunctionType(fn.__code__, dict(fn.__globals__, DiffusionPlanner=factory(mode)),
                        fn.__name__, fn.__defaults__, fn.__closure__)
    return loop(*pool, "diffusion", "route", True, seed, config,
                log=lambda line: print(mode, line, flush=True), device=device)


def restore(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = factory(saved["mode"])()
    model.load_state_dict(saved["state"], strict=True)
    return model.to(device).eval()


def subset(pool):
    # Include both cities and hold the row indices fixed across arms.
    def pick(data, n):
        idx = np.linspace(0, len(data["target"])-1, n, dtype=int)
        return {k:v[idx] for k,v in data.items()}
    return pick(pool[0],32), pick(pool[1],8), pool[2]


def complete(folder, mode, seed, key):
    if not folder.exists():
        return False
    report = json.loads((folder/"metrics.json").read_bytes())
    if (report["mode"],report["seed"],report["inputs"],report["weights"]) != (
            mode, seed, key, digest(folder/"model.pt")):
        raise ValueError(f"Existing run differs: {folder}")
    return True


def train(mode, seed, pool, device, key, smoke=False):
    folder = OUT/f"{mode}_{seed}"
    if not smoke and complete(folder, mode, seed, key):
        print("Verified existing", folder, flush=True)
        return
    config = dict(p2.DIFFUSION)
    if smoke:
        config.update(epochs=1, batch=8)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    state, epoch, history = fit(mode, seed, pool, config, device)
    if epoch < 0 or not all(np.isfinite([r["train_loss"], r["val_loss"]]).all() for r in history):
        raise ValueError("Invalid training result")
    with TemporaryDirectory(dir=OUT) as tmp:
        staging = Path(tmp)/"run"
        staging.mkdir()
        weight = staging/"model.pt"
        torch.save(dict(state=state, mode=mode, seed=seed, epoch=epoch, config=config, inputs=key,
                        head="diffusion", variant="route", recipe="A3", mirror=True,
                        segments_sha256=pool[2].sha256), weight)
        model = restore(weight, device)
        metrics = p2.plan_errors(model, "diffusion", pool[1], pool[2], True, seed)
        record = dict(mode=mode, seed=seed, config=config, inputs=key, weights=digest(weight),
                      best_epoch=epoch, history=history, validation_plans=metrics,
                      python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                      cuda=torch.version.cuda, hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu",
                      peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                      parameters=sum(p.numel() for p in model.parameters()),
                      rows=[len(d["target"]) for d in pool[:2]], smoke=smoke)
        text = json.dumps(record, indent=2, allow_nan=False)+"\n"
        (staging/"metrics.json").write_text(text, encoding="utf8")
        if not smoke:
            staging.rename(folder)
        print(mode, seed, "checkpoint reload and evaluation OK", flush=True)
        return record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["check","all","train"])
    cli.add_argument("mode", nargs="?", choices=MODES)
    cli.add_argument("seed", nargs="?", type=int, choices=p2.SEEDS)
    args = cli.parse_args()
    if (args.action=="train" and (args.mode,args.seed) not in JOBS) or (
            args.action!="train" and args.mode is not None):
        cli.error("Use check, all or train MODE SEED")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device=="cpu" and args.action!="check":
        cli.error("Full runs require CUDA")
    torch.set_num_threads(4)
    report = verify()
    key = digest(ROOT/MANIFEST)
    if sum(p2.parts("A3"), ()) != PARTS:
        raise ValueError("Split drift")
    pool = p2.load_pool("A3")
    for data, split in zip(pool[:2], ("train","validation")):
        if len(data["target"]) != report["totals"][split]["rows"]:
            raise ValueError("Sample count drift")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "check":
        small = subset(pool)
        reports = [train(m,17,small,device,key,True) for m in MODES]
        (OUT/"smoke.json").write_text(json.dumps(reports,indent=2), encoding="utf8")
    else:
        for mode, seed in (JOBS if args.action=="all" else [(args.mode,args.seed)]):
            train(mode,seed,pool,device,key)


if __name__ == "__main__":
    main()
