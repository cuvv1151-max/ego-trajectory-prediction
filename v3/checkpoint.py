"""Cache deterministic diffusion and H2 outputs, leaving v1 and dynamics live."""
import hashlib
from types import FunctionType, MethodType

import numpy as np


def key_for(*values):
    h = hashlib.sha256()
    for value in values:
        a = np.ascontiguousarray(value)
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(a.view(np.uint8))
    return h.hexdigest()


def memo(path, signature, compute):
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["signature"]) != signature:
                raise ValueError(f"Checkpoint input mismatch: {path}")
            return z["value"]
    value = compute()
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite checkpoint")
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, value=value, signature=signature)
    tmp.replace(path)
    return value


def checkpoint(planner, executor, folder, identity):
    folder.mkdir(parents=True, exist_ok=True)
    original = planner.plan.__func__
    draw = original.__globals__["sample_rows"]

    def sample(model, samples, table, route, keys, count, chunk):
        tick = keys[0][-1]
        signature = key_for(identity, keys, count, chunk, route, *samples.values())
        return memo(folder/f"draw{tick}.npz", signature,
                    lambda: draw(model, samples, table, route, keys, count, chunk))

    fn = FunctionType(original.__code__, dict(original.__globals__, sample_rows=sample))
    planner.plan = MethodType(fn, planner)

    def execute(state, plan, tick):
        signature = key_for(identity, tick, state, plan)
        return memo(folder/f"control{tick}.npz", signature, lambda: executor(state, plan, tick))
    return execute
