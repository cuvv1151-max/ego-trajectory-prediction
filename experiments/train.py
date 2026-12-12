import sys, hashlib
from pathlib import Path
import numpy as np
from src.datasets.nuscenes import load
from src.features.motion import features
from src.models.residual_mlp import train_residual
from src.settings import CFG, OUT

data = features(*load(Path(sys.argv[1])))
S = data["S"]
order = sorted(set(S), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
val = np.isin(S, order[: len(order) // 5])
assert (~val).sum() == 20468 and val.sum() == 5088
np.savez(OUT / "source_val.npz", **{k: v[val] for k, v in data.items()})
np.savez(OUT / "source.npz", val=val, **data)
for seed in CFG["seeds"]:
    pred = train_residual(
        data["X"], data["B"], seed, ~val, data["Y"], OUT / f"motion_{seed}.npz"
    )
    print(seed, np.linalg.norm(pred[val] - data["Y"][val], axis=2).mean())
