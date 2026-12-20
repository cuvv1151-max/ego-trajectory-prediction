"""V3.9d. Keep V3.3 fit, validation and checkpoint semantics isolated."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from v3 import train as baseline
from v3.prepare import PARTS, digest
from v39.attention import MapDiffusion
from v39.package import DEST, verify_bundle

MODE = "map_attention"
SEEDS = (17,37,73)
ROWS = [96383,30135]


def factory(mode):
    if mode != MODE:
        raise ValueError(mode)
    return MapDiffusion


def bind(fn, **overrides):
    # Private globals keep original V3.3 imports and replay code unchanged.
    return FunctionType(fn.__code__, dict(fn.__globals__, **overrides),
                        fn.__name__, fn.__defaults__, fn.__closure__)


restore = bind(baseline.restore, factory=factory)
fit = bind(baseline.fit, factory=factory)


def complete(folder, mode, seed, key):
    if not baseline.complete(folder,mode,seed,key):
        return False
    r = json.loads((folder/"metrics.json").read_bytes())
    if (r["smoke"] or r["rows"]!=ROWS or r["config"]!=baseline.p2.DIFFUSION
            or r["parameters"]!=1373778 or not r["history"]):
        raise ValueError("Unexpected training metadata")
    saved = torch.load(folder/"model.pt",map_location="cpu",weights_only=True)
    for field,value in dict(mode=MODE,seed=seed,inputs=key,config=r["config"],
                            epoch=r["best_epoch"],recipe="A3",mirror=True,
                            head="diffusion",variant="route").items():
        if saved[field]!=value:
            raise ValueError(field)
    model = restore(folder/"model.pt")
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    return True


def export(out,key):
    target = out/"v39d_results.zip"
    with TemporaryDirectory(dir=out) as tmp:
        archive = Path(tmp)/target.name
        with ZipFile(archive,"x",ZIP_DEFLATED) as z:
            for seed in SEEDS:
                folder = out/f"{MODE}_{seed}"
                if not complete(folder,MODE,seed,key):
                    raise ValueError("Incomplete seed set")
                for name in ("model.pt","metrics.json"):
                    z.write(folder/name,f"{folder.name}/{name}")
        with ZipFile(archive) as z:
            if len(z.namelist())!=6 or z.testzip():
                raise ValueError("Invalid result archive")
        archive.replace(target)
    print("Verified three seeds",target,digest(target),flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","all","train","export"))
    cli.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    args = cli.parse_args()
    if (args.action=="train") != (args.seed is not None):
        cli.error("Use check, all, train SEED or export")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device=="cpu" and args.action in ("train","all"):
        cli.error("Full training requires CUDA")
    torch.set_num_threads(4)
    key = verify_bundle()
    out = DEST/key[:12]
    out.mkdir(parents=True,exist_ok=True)
    print("Inputs",key,"device",device,flush=True)
    if args.action=="export":
        return export(out,key)
    p2 = baseline.p2
    if sum(p2.parts("A3"),())!=PARTS or tuple(p2.SEEDS)!=SEEDS:
        raise ValueError("Protocol drift")
    pool = p2.load_pool("A3")
    if [len(d["target"]) for d in pool[:2]]!=ROWS:
        raise ValueError("Row drift")
    train = bind(baseline.train,OUT=out,restore=restore,fit=fit,complete=complete)
    if args.action=="check":
        report = train(MODE,17,baseline.subset(pool),device,key,True)
        (out/f"smoke_{device}.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print("Smoke",report["rows"],report["validation_plans"],flush=True)
        return
    for seed in (SEEDS if args.action=="all" else (args.seed,)):
        train(MODE,seed,pool,device,key)
        if not complete(out/f"{MODE}_{seed}",MODE,seed,key):
            raise ValueError("Missing run")
    if args.action=="all":
        export(out,key)


if __name__=="__main__":
    main()
