from src.settings import OUT, CFG, ROOT
from pathlib import Path
import json, hashlib

p = OUT
logs = json.loads((p / "nuplan_split.json").read_text())
reserved = [r for r in logs.values() if r["partition"] == "reserve"]
test = set()
for city in sorted(set(r["city"] for r in reserved)):
    keys = {r["parent"] for r in reserved if r["city"] == city}
    test.update(
        sorted(
            keys, key=lambda k: hashlib.sha256(("low-speed-v1:" + k).encode()).digest()
        )[: max(1, round(len(keys) * 0.33))]
    )
for r in reserved:
    r["partition"] = "test" if r["parent"] in test else "dev"
assert (
    len({r["parent"] for r in logs.values()})
    == len(set((r["parent"], r["partition"]) for r in logs.values()))
    == 52
)
s = json.dumps(logs, indent=2, sort_keys=True)
f = p / "gate_split.json"
if f.exists():
    assert f.read_text() == s
else:
    f.write_text(s)
print(len(test), hashlib.sha256(s.encode()).hexdigest())
