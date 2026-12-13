"""Record the development choice and check for unused local parent drives."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from experiments.prepare_boston import parent, ROOT as OLD, OUT
from experiments.multicity_split import split,digest
from experiments.neighbor_attention import DIR,SEEDS


def lock(root):
    mini = {parent(p) for p in (root/"data/cache/mini").rglob("*.db")}
    if not mini:
        raise ValueError("Mini required")
    used = mini.union(json.loads((OLD/"plan.json").read_text())["drives"],
                      json.loads((OUT.parent/"pittsburgh_split.json").read_text())["groups"],
                      *split().values())
    for path in root.glob("*train*.zip"):
        with zipfile.ZipFile(path) as z:
            drives = {parent(k) for k in z.namelist() if k.endswith(".db")}
        print(path.name,len(drives),"unused",len(drives-used))
    record = dict(split=digest(),candidate="single",reference="student",seeds=list(SEEDS),
                  primary="slowing mean_error",guardrails=["overall mean_error","overlap","off_map"],
                  weights={})
    for s in SEEDS:
        p = DIR/f"single_{s}.pt"
        record["weights"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    dst = DIR/"confirmation.json"
    if dst.exists() and json.loads(dst.read_text())!=record:
        raise ValueError("Confirmation weights changed")
    dst.write_text(json.dumps(record,sort_keys=True,indent=2))


if __name__=="__main__":
    lock(Path(sys.argv[1]))
