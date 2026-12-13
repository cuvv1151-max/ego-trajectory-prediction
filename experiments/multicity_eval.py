"""Six-second paired replay on development or the locked test partitions."""
import hashlib
import sys
import json
from pathlib import Path
import numpy as np
import torch
from experiments.multicity_split import ROOT, load, digest, TEST
from experiments.multicity_train import METHODS, Head, SEEDS, load_student, LOCK, manifest
from experiments.train_ppo import sample
from experiments.replay_frenet import Policy
from experiments.closed_loop import run
from experiments.evaluate_loop import measure, align
from src.features.hdmap import read_map

ALL = ("student", *METHODS)


def hashes():
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
            (ROOT/f"{m}_{s}.pt" for m in METHODS for s in SEEDS)}


def check_choice():
    frozen = json.loads((ROOT/"choice.json").read_text())
    assert frozen["split"]==digest() and frozen["weights"]==hashes()
    return frozen


def stats(trace,d,rings):
    np.testing.assert_allclose(trace[:,0,:3],d["poses"][:,4])
    pose = align(trace,d["times"][:,4:])
    metrics = measure(pose,d["poses"][:,4:],d["boxes"],d["offsets"],rings,trace)
    metrics["reaches_2m"] = (np.linalg.norm(pose[:,:,:2]-pose[:,:1,:2],axis=2).max(1)>=2).astype(float)
    assert all(np.isfinite(v).all() for v in metrics.values())
    return metrics


def simulate(policy,d):
    trace = run(policy,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"],
                lead_hook=policy.observe)
    assert len(policy.active)==12
    return trace,np.stack(policy.active)


def evaluate(path,part,seed):
    assert seed in SEEDS and manifest()==json.loads(LOCK.read_text())
    if part in TEST:
        check_choice()
    else:
        assert part=="dev"
    d = load(part)
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    net = load_student(layers,d["parent"],seed,"student")
    result = dict(T=d["T"],parent=d["parent"],split=digest(),hashes=json.dumps(hashes(),sort_keys=True))
    # Zero coefficients recover the student. No trajectory can change before
    # the first proposal, so reuse the traces without any activation.
    baseline,active = simulate(Policy(net,layers,Head().eval(),1),d)
    ids = np.flatnonzero(active.any(0))
    assert len(ids)
    selected = sample(d,ids)
    result["active"] = active
    for method in ALL:
        trace = baseline.copy()
        if method!="student":
            p = torch.load(ROOT/f"{method}_{seed}.pt",map_location="cpu",weights_only=True)
            assert (p["method"],p["seed"],p["split"])==(method,seed,digest())
            head = Head()
            head.load_state_dict(p["state"])
            changed,flags = simulate(Policy(net,layers,head.eval(),1),selected)
            assert flags.any(0).all()
            np.testing.assert_array_equal(flags.argmax(0),active[:,ids].argmax(0))
            trace[ids] = changed
        values = stats(trace,d,rings)
        result.update({method+"/"+k:v for k,v in values.items()})
        print(part,seed,method,len(ids),flush=True)
    np.savez(ROOT/f"eval_{part}_{seed}.npz",**result)


if __name__=="__main__":
    torch.set_num_threads(2)
    evaluate(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
