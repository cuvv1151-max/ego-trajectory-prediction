"""Frozen comparison on previously evaluated Pittsburgh holdout drives."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.closed_loop import run
from experiments.evaluate_bc import summary
from experiments.evaluate_loop import align, measure
from experiments.evaluate_mined import Policy
from experiments.evaluate_multimodal import save
from experiments.prepare_joint import assign
from experiments.train_distill import load_student
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from src.features.hdmap import read_map
from src.features.signals import SignalContext
from src.models.mined_policy import LowSpeedHead

MODELS = ("student", "penalty_075")
LOCK = OUT / "holdout_lock.json"


def check_partition(fields, seen):
    for key in ("parent", "S", "T"):
        ids = set(fields[key])
        if not ids or not ids.isdisjoint(seen[key]):
            raise ValueError("Empty partition or shared " + key)
        seen[key].update(ids)


def audit():
    plan = json.loads((OUT / "split.json").read_text())
    old = json.loads((OUT.parent / "pittsburgh_split.json").read_text())["groups"]
    assert assign(old) == plan
    seen = {k:set() for k in ("parent", "S", "T")}
    with np.load(OUT.parent / "pittsburgh.npz") as z:
        check_partition(z, seen)
    rows = []
    for part in ("train", "dev", "test"):
        d = read_replay(part)
        with np.load(OUT / (part + ".npz")) as z:
            check_partition(z, seen)
            assert set(z["parent"]) == {k for k in plan if plan[k] == part}
            scenes = z["S"]
            assert len(set(scenes[d["idx"]])) == len(d["idx"])
            if part != "train":
                assert set(d["parent"]) == set(z["parent"])
            rows.append([part, len(set(z["parent"])), len(set(scenes)), len(z["T"]),
                         len(set(d["parent"])), len(d["idx"])])
    save("holdout_audit", "partition drives scenes windows replay_drives episodes", rows)
    print(rows, flush=True)


def manifest():
    names = ["mixed", "hdmap_geometry", "one", "multi", "student", "roll_hard", "penalty_075"]
    hashes = {}
    for seed in SEEDS:
        for name in names:
            file = OUT / f"{name}_{seed}.pt"
            hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return dict(split=verified(), seeds=list(SEEDS), penalty=.75, checkpoints=hashes,
                rule="higher mean start crossing and no higher mean hold crossing versus student")


def head_for(seed):
    packs = []
    for name in ("roll_hard", "penalty_075"):
        pack = torch.load(OUT / f"{name}_{seed}.pt", weights_only=True, map_location="cpu")
        assert (pack["method"], pack["seed"], pack["digest"]) == (name, seed, verified())
        packs.append(pack)
    assert packs[1]["penalty"] == .75
    expected = packs[0]["state"]["weight"].clone()
    expected[0] -= .75
    torch.testing.assert_close(packs[1]["state"]["weight"], expected, atol=0, rtol=0)
    head = LowSpeedHead()
    head.load_state_dict(packs[1]["state"])
    return head.eval()


def freeze():
    audit()
    for seed in SEEDS:
        head_for(seed)
    current = manifest()
    if LOCK.exists() and json.loads(LOCK.read_text()) != current:
        raise ValueError("Frozen experiment changed")
    LOCK.write_text(json.dumps(current, sort_keys=True, indent=2))


@torch.no_grad()
def evaluate(path, seed):
    assert seed in SEEDS and manifest() == json.loads(LOCK.read_text())
    torch.set_num_threads(3)
    replay_pair(path, seed, read_replay("test"), OUT / "signals_test.npz", "holdout")


@torch.no_grad()
def replay_pair(path, seed, d, signals, prefix):
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    student = load_student(layers, d["parent"], seed, "student")
    lights = SignalContext(path, layers, signals, d)
    adjusted = Policy(student, head_for(seed), lights)
    result = dict(idx=d["idx"], parent=d["parent"])
    for name, policy in zip(MODELS, (student, adjusted)):
        trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
        stats["reaches_2m"] = (peak >= 2).astype(float)
        assert all(np.isfinite(v).all() for v in stats.values())
        result.update({name + "/" + k:v for k,v in stats.items()})
        np.savez(OUT / f"{prefix}_{name}_{seed}.npz", idx=d["idx"], trace=trace)
        print(seed, name, len(trace), flush=True)
    assert adjusted.tick == 12
    np.savez(OUT / f"{prefix}_metrics_{seed}.npz", **result,
             lock=hashlib.sha256(LOCK.read_bytes()).hexdigest())


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "summary":
        assert manifest() == json.loads(LOCK.read_text())
        for seed in SEEDS:
            with np.load(OUT / f"holdout_metrics_{seed}.npz") as z:
                assert z["lock"].item() == hashlib.sha256(LOCK.read_bytes()).hexdigest()
        summary("holdout", MODELS, [(MODELS[1], MODELS[0])], part="test")
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]))
