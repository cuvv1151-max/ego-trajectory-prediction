"""Run python -m src.datasets.nuplan PATH_TO_MINI. SQLite inputs opened read-only."""

import numpy as np, sqlite3, sys, json, hashlib, re
from pathlib import Path
from collections import defaultdict
from contextlib import closing
from src.settings import OUT as out
from src.datasets.nuplan_log import extract

files = sorted(Path(sys.argv[1]).glob("*.db"))


def op(p):
    return closing(sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True))


groups = defaultdict(set)
logs = {}
for p in files:
    with op(p) as c:
        city, name = c.execute("select location,logfile from log").fetchone()
    parent = re.sub(r"_\d+_\d+$", "", name)
    groups[city].add(parent)
    logs[p] = (city, name, parent)
assert len(files) == 64
held = set()
for city, keys in sorted(groups.items()):
    order = sorted(
        keys, key=lambda k: hashlib.sha256(("external-v1:" + k).encode()).digest()
    )
    held.update(order[: max(1, round(0.2 * len(keys)))])
split = {
    n: dict(city=c, parent=k, partition="external" if k in held else "reserve")
    for c, n, k in logs.values()
}
(out / "nuplan_split.json").write_text(json.dumps(split, indent=2, sort_keys=True))


allrows = defaultdict(list)
for i, p in enumerate(files):
    city, name, parent = logs[p]
    with op(p) as c:
        data = extract(c)
    n = len(data["T"])
    for k in ["X", "B", "Y"]:
        assert np.isfinite(data[k]).all()
    for k, v in dict(
        city=city, log=name, parent=parent, partition=split[name]["partition"]
    ).items():
        data[k] = np.repeat(v, n)
    for k, v in data.items():
        allrows[k].append(v)
    print(i + 1, city, n, flush=True)
result = {k: np.concatenate(v) for k, v in allrows.items()}
assert len(result["X"]) == 38487
assert len(set(zip(result["log"], result["T"]))) == 38487
np.savez_compressed(out / "target.npz", **result)
