"""Speed-dependent routing only while the round 5.5 lead gate is open."""
from pathlib import Path
import sys
import numpy as np
import torch
from experiments.history58 import (DIR, SEEDS, METRICS, Dynamic, Expert, digest, inputs,
                                   features, replace, run, stats, subset)
from experiments.history59_fit import Router, forecast
from src.models.bicycle import world_plan

MODES = ("hard", "weighted", "switch", "smooth", "learned")


def mix_weight(mode, x, router):
    speed = x[:, :1]
    if mode == "hard":
        return torch.zeros_like(speed)
    if mode == "weighted":
        return torch.ones_like(speed)
    if mode == "switch":
        return (speed >= .1).float()
    if mode == "smooth":
        t = ((speed-.05)/.1).clamp(0,1)
        return t*t*(3-2*t)
    if mode == "learned":
        return router(x)
    raise ValueError(mode)


def revision(world):
    # Compare t+1.5 with (t+0.5)+1.0 in a common frame.
    return np.linalg.norm(world[:,1:,1]-world[:,:-1,2],axis=-1)


class Mix(Dynamic):
    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        original = super().plan(mode, pose, raw, actors)
        x = torch.tensor(features(raw),dtype=torch.float32)
        w = mix_weight(self.variant,x,self.router)
        a = forecast(self.hard,x)
        b = forecast(self.weighted,x)
        plan = replace(original,self.active[-1],torch.lerp(a,b,w).numpy())
        self.weights.append(w[:,0].numpy())
        self.world.append(world_plan(pose,plan))
        if len(self.active)==1:
            self.first = plan
        return plan


def restore(model, prefix, seed):
    pack = torch.load(DIR/f"{prefix}_{seed}.pt",map_location="cpu",weights_only=True)
    assert (pack["split"], pack["seed"]) == (digest(),seed)
    model.load_state_dict(pack["state"])
    return model.eval()


def check_field(key, cached, full):
    """Exact events; bound each trajectory error independently of its magnitude."""
    if key in ("active", "overlap", "off_map", "reaches_2m"):
        np.testing.assert_array_equal(cached, full)
        return 0.0
    if not (np.isfinite(cached).all() and np.isfinite(full).all()):
        raise ValueError(key)
    # Half the 0.0001 m reporting increment for the six-second endpoint only.
    atol = 5e-5 if key == "final_error" else 1e-5
    np.testing.assert_allclose(cached, full, atol=atol, rtol=0, err_msg=key)
    return float(np.max(np.abs(cached-full)))


def option(argv, name):
    """Last --name=value in argv, else None."""
    hits = [a.split("=",1)[1] for a in argv if a.startswith(f"--{name}=")]
    return hits[-1] if hits else None


def evaluate(path,seed,verify=False,only=None,tag=None):
    """only restricts the modes; tag writes h59_{tag}_* instead of the canonical files."""
    assert seed in SEEDS and (only is None or only in MODES)
    assert not (verify and tag), "verify never writes canonical files"
    gate, full = inputs()
    p = Mix(gate,seed,path,"lead")
    p.hard = restore(Expert(),"h58_hard",seed)
    p.weighted = restore(Expert(),"h57",seed)
    p.router = restore(Router(),"h59_router",seed)
    rings = list(p.layers[1].values()) + p.layers[2]
    with np.load(DIR/f"h57_weighted_{seed}.npz") as z:
        assert z["split"].item()==digest() and z["seed"]==seed
        np.testing.assert_array_equal(z["T"],full["T"])
        ref = {k:z[k] for k in (*METRICS,"first","active")}
    ever = ref["active"].any(1)
    take = np.ones_like(ever) if verify else ever
    d = subset(full,take)
    for mode in MODES:
        if verify and mode not in ("smooth", "switch"):
            continue
        if only is not None and mode != only:
            continue
        p.variant, p.active, p.world, p.weights = mode, [], [], []
        trace = run(p,"greedy",d["poses"][:,:5],d["times"][:,:5],d["boxes"],d["offsets"])
        values = stats(trace,d,rings)
        a = np.stack(p.active,1)
        np.testing.assert_array_equal(a.any(1),ever[take])
        np.testing.assert_array_equal(a.argmax(1),ref["active"][take].argmax(1))
        out = {k:ref[k].copy() for k in (*METRICS,"first","active")}
        for k in METRICS:
            out[k][take] = values[k]
        out["first"][take] = p.first
        out["active"][take] = a
        np.testing.assert_allclose(out["first"][:,:,1],ref["first"][:,:,1],atol=1e-5)
        out["revision"] = revision(np.stack(p.world,1))[ever[take]]
        out["weight"] = np.stack(p.weights,1)[ever[take]]
        dest = DIR/f"h59_{mode}_{seed}.npz"
        meta = dict(seed=seed,mode=mode,T=full["T"],split=digest(),ever=ever)
        if verify:
            # Keep the full replay so a failed check can be audited field by field.
            np.savez(DIR/f"h59_full_{mode}_{seed}.npz",**meta,**out)
        if mode in ("hard","weighted") or verify:
            src = dest if verify else DIR/(f"h58_eval_hard_{seed}.npz" if mode=="hard" else f"h57_weighted_{seed}.npz")
            with np.load(src) as old:
                assert old["split"].item()==digest() and old["seed"]==seed
                np.testing.assert_array_equal(old["T"],full["T"])
                check_field("active",old["used" if mode=="hard" else "active"],out["active"])
                for k in (*METRICS,"first"):
                    delta = check_field(k,old[k],out[k])
                    if verify:
                        print(seed, mode, k, delta, flush=True)
                if verify:
                    for k in ("revision","weight"):
                        print(seed, mode, k, check_field(k,old[k],out[k]), flush=True)
        if not verify:
            np.savez(DIR/f"h59_{tag}_{mode}_{seed}.npz" if tag else dest,**meta,**out)
        print(seed,mode,out["mean_error"].mean(),"verified" if verify else "saved",flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    evaluate(Path(sys.argv[1]),int(sys.argv[2]),"--verify" in sys.argv,
             option(sys.argv,"only"),option(sys.argv,"tag"))
